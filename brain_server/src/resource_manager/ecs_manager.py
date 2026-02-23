import asyncio
import csv
from enum import IntFlag
import os
import time
from typing import Optional

from loguru import logger

from aliyun_sdk_api.aliyun_client import AliyunClient
from common.bs_config import BSConfig
from common.scheduler_grpc_client import SchedulerGrpcClient
from resource_manager.ecs_tracker import ECSEventType, ECSInstanceTracker
from resource_manager.resource_monitor_request import (
    ResourceMonitorRequest,
    ResourceMonitorRequestQueue,
    ResourceMonitorRequestStatus,
)
from scheduler.common.job_state import ScheduleJobState
from server_resource.ecs_instance import ECSInstance
from resource_manager.resource_pool import AllocResult, DedicatedResourcePool, SharedResourcePool
from resource_manager.resource_request import (
    FreeStageResourceRequest,
    FreeStageResourceRequestQueue,
    ResourceRequest,
    ResourceRequestPQ,
    UpdateResourceRequestResult,
)


# Manage ECS instance resources in the resource pool
class ECSManager:
    class AllocType(IntFlag):
        SHARED = 1
        DEDICATED = 2

    def __init__(self, config: BSConfig):
        self.config = config
        self.aliyun_client = AliyunClient(config)
        self.ecs_tracker = ECSInstanceTracker(config)

        # Initialize, will be maintained later
        # instance_id -> ECSInstance
        self.scheduler_instance_id: Optional[str] = os.environ.get("SCHEDULER_INSTANCE_ID", None)
        self.ecs_instances: dict[str, ECSInstance] = dict()
        self.ecs_instance_ref: dict[str, set[str]] = dict()
        self.shared_pool = SharedResourcePool("shared_pool", config)
        self.dedicated_pool = DedicatedResourcePool(config)
        # request_id -> list[instance_id]
        self.rr_instances = dict[str, list[str]]()
        # request_id -> timestamp
        self.bind_timestamp = dict[str, float]()
        self.rr_unbind_instances = dict[str, list[str]]()
        self.rr_pq = ResourceRequestPQ(config)
        self.free_rr_queue = FreeStageResourceRequestQueue()
        self.new_request_event = asyncio.Event()

        # Resource monitoring related
        self.monitoring_queue = ResourceMonitorRequestQueue()
        # Track free requests waiting for resource monitoring to complete
        self.pending_free_requests = dict[str, FreeStageResourceRequest]()  # request_id -> FreeStageResourceRequest

        self.alloc_notify_file = "/tmp/alloc_notify.csv"
        self._init_notify_files()

        self.scheduler_grpc_client = SchedulerGrpcClient()

        self.start()

    def estimate_stage_cold_start_time(self, job_state: ScheduleJobState) -> ScheduleJobState:
        if not self.config.enable_cold_start_aware:
            job_state.stage_cold_start_times = {}
            return job_state
        # first time recommendation not completed yet
        if not job_state.first_recommendation_completed:
            leaf_stages = job_state.job_info.get_leaf_stages()
            for leaf_stage_id in leaf_stages:
                resource = job_state.recommend_resource.get(leaf_stage_id)
                if resource is None:
                    logger.warning(
                        f"Stage resource not found for leaf stage {leaf_stage_id} in job {job_state.job_id}."
                    )
                    continue
                if (
                    not self.shared_pool.has_enough_resource(resource)
                    and leaf_stage_id not in job_state.stage_cold_start_times
                ):
                    job_state.stage_cold_start_times[leaf_stage_id] = self.config.cold_start_time
                    logger.debug(
                        f"Estimated cold start time for leaf stage {leaf_stage_id} in job {job_state.job_id}: {self.config.cold_start_time} ms"
                    )
            return job_state

        for stage in job_state.job_info.stages.keys():
            if (
                job_state.job_info.is_success_stage(stage)
                or job_state.job_info.scheduled_stages.get(stage, None) is not None
            ):
                job_state.stage_cold_start_times[stage] = 0
            resource = job_state.recommend_resource.get(stage)
            if resource is None:
                logger.warning(f"Stage resource not found for stage {stage} in job {job_state.job_id}.")
                continue
            if job_state.job_info.stage_can_run(stage):
                rr_id = f"{job_state.job_id}:{stage}"
                resource_requested_time = self.rr_pq.rr_process_timestamp.get(rr_id, None)
                if resource_requested_time is None:
                    if (
                        not self.shared_pool.has_enough_resource(resource)
                        and stage not in job_state.stage_cold_start_times
                    ):
                        job_state.stage_cold_start_times[stage] = self.config.cold_start_time
                        logger.debug(
                            f"Estimated cold start time for stage {stage} in job {job_state.job_id}: {job_state.stage_cold_start_times[stage]} ms"
                        )
                    else:
                        job_state.stage_cold_start_times[stage] = 0
                else:
                    resource_requested_duration = time.time() - resource_requested_time
                    remain_cold_start_time_ms = self.config.cold_start_time - int(resource_requested_duration * 1000)
                    while remain_cold_start_time_ms <= 0:
                        job_state.cold_start_coefficient[stage] = job_state.cold_start_coefficient.get(stage, 1.0) * 1.1
                        remain_cold_start_time_ms = int(
                            self.config.cold_start_time * job_state.cold_start_coefficient[stage]
                        ) - int(resource_requested_duration * 1000)
                    job_state.stage_cold_start_times[stage] = remain_cold_start_time_ms
                    logger.debug(
                        f"Estimated cold start time for stage {stage} in job {job_state.job_id}: {job_state.stage_cold_start_times[stage]} ms"
                    )
            else:
                job_state.stage_cold_start_times[stage] = 0
        return job_state

    def add_ecs_instance_ref(self, instance_id: str, rr_id: str):
        if instance_id not in self.ecs_instance_ref:
            self.ecs_instance_ref[instance_id] = set()
        self.ecs_instance_ref[instance_id].add(rr_id)
        logger.debug(f"Added {rr_id}: {self.ecs_instance_ref[instance_id]} Refs to ECS instance {instance_id}")
        logger.debug(f"Current ECS instance refs: {self.ecs_instance_ref}")

    def remove_ecs_instance_ref(self, instance_id: str, rr_id: str):
        if instance_id in self.ecs_instance_ref:
            self.ecs_instance_ref[instance_id].discard(rr_id)
            if not self.ecs_instance_ref[instance_id]:
                del self.ecs_instance_ref[instance_id]
            logger.debug(
                f"Removed {rr_id}: {self.ecs_instance_ref.get(instance_id, set())} Refs from ECS instance {instance_id}"
            )
            logger.debug(f"Current ECS instance refs: {self.ecs_instance_ref}")

    def check_ecs_no_ref(self, instance_id: str) -> bool:
        logger.debug(f"Checking ECS instance {instance_id} refs: {self.ecs_instance_ref.get(instance_id, set())}")
        return instance_id not in self.ecs_instance_ref or len(self.ecs_instance_ref[instance_id]) == 0

    def get_shared_pool_mostly_ecs_type(self) -> str:
        """
        Returns the ecs_instance_type with the most quantity in the current shared resource pool.
        default is "ecs.c8i.large"
        """
        return self.shared_pool.mostly_ecs_type()

    def allow_free_all_resources(self):
        self.shared_pool.allow_free_all()

    def allow_free_stage_resource(
        self, job_id: str, stage_id: int, update_stage_ecs_instance_ids: set[str]
    ) -> tuple[list[str], set[str]]:
        """
        Allow releasing resources for a specific stage.
        Returns the list of instance IDs that are allowed to be released, and the list of instance IDs to be filtered out.
        """

        request_id = f"{job_id}:{stage_id}"
        ecs_instance_ids = self.rr_unbind_instances.get(request_id, [])
        if not ecs_instance_ids:
            logger.warning(f"ECSManager allow_free_stage_resource: {request_id} has no bound resources")
            return [], set()
        filtered_instance_ids = set(ecs_instance_ids).intersection(update_stage_ecs_instance_ids)
        shared_instance_ids, _ = self.divide_instance_ids_by_pool(ecs_instance_ids)
        success_allow_free_instance_ids = []
        for ecs_instance_id in shared_instance_ids:
            ecs_instance = self.ecs_instances.get(ecs_instance_id)
            if ecs_instance is None:
                raise ValueError(
                    f"allow_free_stage_resource: ECS instance {ecs_instance_id} not found in ecs_instances"
                )
            logger.debug(f"Check ECS Instance Ref: {self.ecs_instance_ref}")
            self.remove_ecs_instance_ref(ecs_instance_id, request_id)
            if not self.check_ecs_no_ref(ecs_instance_id):
                filtered_instance_ids.add(ecs_instance_id)
                continue
            # TODO: May not need update_stage_ecs_instance_ids filtering, use reference count management instead
            if ecs_instance_id in filtered_instance_ids:
                continue
            allow_success = self.shared_pool.allow_free(ecs_instance_id)
            if allow_success:
                success_allow_free_instance_ids.append(ecs_instance_id)

        logger.info(
            f"ECSManager allow_free_stage_resource: {request_id} resources {success_allow_free_instance_ids} allowed to be freed, filtered_instance_ids: {filtered_instance_ids}"
        )
        return success_allow_free_instance_ids, filtered_instance_ids

    async def shap_shared_pool(self, target_size: int, shap_id: int, for_prepare: bool = False):
        logger.debug(self.shared_pool.describe())
        if self.shared_pool.get_shared_pool_size() > target_size:
            current_size, removed_instances = self.shared_pool.shap_down(target_size, self.ecs_tracker)
            if current_size != target_size:
                logger.warning(
                    f"ECSManager shap_shared_pool: shap down shared pool to target size {target_size} failed, "
                    f"current size is {current_size}"
                )
            if removed_instances is None:
                return
            removed_instances_ids = [instance.instance_id for instance in removed_instances]
            if not removed_instances_ids:
                logger.debug(
                    f"ECSManager shap_shared_pool: no instances were removed to reach target size {target_size}"
                )
                return
            self.free_rr_queue.add_request(
                FreeStageResourceRequest(
                    job_id="shared_pool_shapdown",
                    stage_id=shap_id,
                    free_instance_ids=removed_instances_ids,
                )
            )
            self.new_request_event.set()
        elif self.shared_pool.get_shared_pool_size() < target_size:
            shapup_instance_ids = await self.shared_pool.shap_up(target_size, self.aliyun_client)
            if not shapup_instance_ids:
                logger.debug(f"ECSManager shap_shared_pool: no instances were added to reach target size {target_size}")
                return
            shap_up_ecs_instances = await self.aliyun_client.async_describe_instances(
                instance_ids=shapup_instance_ids, filter_scheduler_id=self.scheduler_instance_id
            )
            self.ecs_instances.update(shap_up_ecs_instances)
            await asyncio.gather(
                *[
                    self.shared_pool.async_add_ecs_instance(shap_up_ecs_instance, self.ecs_tracker)
                    for shap_up_ecs_instance in shap_up_ecs_instances.values()
                ]
            )
            self.shared_pool.notify_shap_up_finished()

            if shap_id == 1 and for_prepare:
                self.ecs_tracker.track_event(
                    ECSEventType.SHARED_POOL_PREPARE_FINISHED,
                    None,
                    successful=True,
                    details=f"Shap Up: Shared Pool preparation finished with size {target_size}",
                )
                logger.info(f"====Shap Up: Shared Pool preparation finished with size {target_size}====")
            else:
                logger.info(
                    f"ECSManager shap_shared_pool: shared pool shap up finish to target size {target_size}, self.ecs_instances updated size {len(self.ecs_instances)}"
                )

        else:
            logger.info(f"ECSManager shap_shared_pool: shared pool size already at target size {target_size}")

    def _init_notify_files(self):
        """Initialize notification files"""
        if not os.path.exists(self.alloc_notify_file):
            with open(self.alloc_notify_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "job_id", "stage_id", "instance_id"])

    def _write_alloc_notify(self, job_id: str, stage_id: int, instance_ids: list[str]):
        """Append resource allocation information to CSV file"""
        try:
            current_timestamp = int(time.time())  # timestamp in seconds
            with open(self.alloc_notify_file, "a", newline="") as f:
                writer = csv.writer(f)
                for instance_id in instance_ids:
                    writer.writerow([current_timestamp, job_id, stage_id, instance_id])

            logger.info(f"Recorded allocation notify: job={job_id}, stage={stage_id}, instances={instance_ids}")
        except Exception as e:
            logger.error(f"Failed to write alloc notify: {e}")

    def get_ecs_instance(self, ecs_instance_id: str) -> Optional[ECSInstance]:
        """
        Get ECS instance object.
        First check self.ecs_instances, if not found then check shared pool and dedicated pool (because instance may not have been added to self.ecs_instances yet).
        """
        # First check the cache dictionary
        ecs_instance = self.ecs_instances.get(ecs_instance_id)
        if ecs_instance is not None:
            return ecs_instance

        # Check shared pool and dedicated pool in order
        ecs_instance = self.shared_pool.get_ecs_instance(ecs_instance_id)
        if ecs_instance is not None:
            return ecs_instance

        ecs_instance = self.dedicated_pool.get_ecs_instance(ecs_instance_id)
        if ecs_instance is not None:
            return ecs_instance

        logger.warning(f"ECS instance {ecs_instance_id} not found in any pool or cache")
        return None

    def get_ecs_instances_by_rr(self, request_id: str) -> list[ECSInstance]:
        """
        Get ECS instance list by resource request ID
        """
        return [
            self.ecs_instances[instance_id]
            for instance_id in self.rr_instances.get(request_id, [])
            if instance_id in self.ecs_instances
        ]

    def need_update_job_resource(self, old_job_state: ScheduleJobState, new_job_state: ScheduleJobState) -> bool:
        return self.rr_pq.need_update(old_job_state, new_job_state)

    def update_stage_rr(
        self, job_id: str, stage_id: int, pred_start_time: int, resource: Optional[ResourceRequest.Resource]
    ) -> UpdateResourceRequestResult:
        update_result = self.rr_pq.update_rr(job_id, stage_id, pred_start_time, resource)
        logger.debug(
            f"ECSManager update_stage_rr: {job_id}:{stage_id} to pred_start_time={update_result.pred_start_time}, resource={update_result.vm_spec_name}, success={update_result.success}"
        )
        self.ecs_tracker.track_event(
            ECSEventType.UPDATE_PREDICT_STAGE_START_TIME,
            None,
            job_id=job_id,
            stage_id=stage_id,
            instance_type=update_result.vm_spec_name,
            pred_start_timestamp=update_result.pred_start_timestamp,
            successful=update_result.success,
            details=f"Updated resource request for {job_id}:{stage_id} to pred_start_timestamp={update_result.pred_start_timestamp}, resource={resource}, success={update_result.success}",
        )
        self.new_request_event.set()
        return update_result

    def move_from_dedicated_to_shared_pool(self, instance_id: str):
        self.dedicated_pool.remove_ecs_instance(instance_id, self.ecs_tracker)
        # move to shared pool(without force reset)
        self.shared_pool.add_ecs_instance(self.ecs_instances[instance_id], self.ecs_tracker)

    def realloc_resource_request(self, job_id: str, stage_id: int) -> bool:
        rr_id = f"{job_id}:{stage_id}"
        # unbind old instances, if the instance is from dedicated pool, move it to shared pool

        shared_unbind_instance_ids, dedicated_unbind_instance_ids = self.unbind_stage_resource(job_id, stage_id)
        self.rr_unbind_instances.pop(rr_id, None)
        logger.info(
            f"ECSManager realloc_resource_request: unbound shared instances {shared_unbind_instance_ids} for {rr_id}"
        )
        logger.info(
            f"ECSManager realloc_resource_request: unbound dedicated instances {dedicated_unbind_instance_ids} for {rr_id}"
        )

        for instance_id in dedicated_unbind_instance_ids:
            self.move_from_dedicated_to_shared_pool(instance_id)

        logger.info(
            f"ECSManager realloc_resource_request: moved instances {dedicated_unbind_instance_ids} to shared pool for {rr_id}"
        )

        for instance_id in shared_unbind_instance_ids + dedicated_unbind_instance_ids:
            self.shared_pool.allow_free(instance_id)

        readd_rr = self.rr_pq.realloc_rr(rr_id)
        if not readd_rr:
            logger.error(f"ECSManager realloc_resource_request: failed to realloc rr for {rr_id}")
            return False
        self.ecs_tracker.track_event(
            ECSEventType.REALLOC_RESOURCE,
            None,
            job_id=job_id,
            stage_id=stage_id,
            instance_type=readd_rr.resource.ecs_instance_type if readd_rr and readd_rr.resource else None,
            pred_start_timestamp=readd_rr.pred_start_timestamp if readd_rr else None,
            successful=True,
            details=f"Readded resource request for {job_id}:{stage_id}, {readd_rr}",
        )
        return True

    def request_resource(
        self,
        job_id,
        stage_id,
        pred_start_time: int,
        request_timestamp,
        resource: ResourceRequest.Resource,
        realloc: bool,
    ):
        """
        Request resources, job_id and stage_id are used to uniquely identify a request.
        pred_start is the predicted start time.
        resource is the requested resource specification.
        """
        logger.info(
            f"ECSManager requesting resource job: {job_id}, stage: {stage_id}, pred_start_time: {pred_start_time}, resource: {resource.ecs_instance_type} {resource.count}"
        )
        add_success = self.rr_pq.add_rr(job_id, stage_id, pred_start_time, request_timestamp, resource, realloc)
        rr = self.rr_pq.rr_dict.get(f"{job_id}:{stage_id}")
        if not rr:
            logger.warning(f"ECSManager request_resource: no resource request found for {job_id}:{stage_id}")
        pred_start_timestamp = rr.pred_start_timestamp if rr else None
        self.ecs_tracker.track_event(
            ECSEventType.ADD_PREDICT_STAGE_START_TIME,
            None,
            job_id=job_id,
            stage_id=stage_id,
            instance_type=rr.resource.ecs_instance_type if rr and rr.resource else None,
            pred_start_timestamp=pred_start_timestamp,
            successful=add_success,
            details=f"Added resource request for {job_id}:{stage_id} to pred_start_timestamp={pred_start_timestamp}, resource={resource}, success={add_success}",
        )
        # Wake up
        self.new_request_event.set()

    def request_resource_monitoring(
        self, job_id: str, stage_id: int, job_name: str, monitor_ecs_instance: list[ECSInstance]
    ):
        request = ResourceMonitorRequest(
            job_id=job_id, stage_id=stage_id, job_name=job_name, monitor_ecs_instance=monitor_ecs_instance
        )
        success = self.monitoring_queue.add_request(request)
        if success:
            logger.info(f"Added resource monitoring request for {request.request_id}")
            self.new_request_event.set()
        else:
            logger.warning(f"Resource monitoring request already exists for {request.request_id}")

    def request_free_stage_resource_with_monitoring(
        self, job_id: str, stage_id: int, filter_ecs_instance_ids: set[str]
    ):
        """
        Request to release stage resources. If there is a monitoring request, wait for it to complete; otherwise, release resources directly.
        """
        request_id = f"{job_id}:{stage_id}"

        if self.config.enable_resource_monitor and (
            self.monitoring_queue.is_pending(request_id) or self.monitoring_queue.is_processing(request_id)
        ):
            logger.info(f"Waiting for resource monitoring before freeing: {request_id}")
            free_instance_ids = self.rr_unbind_instances.pop(request_id, [])
            if free_instance_ids:
                free_request = FreeStageResourceRequest(
                    job_id, stage_id, self.instance_ids_without_scheduler(free_instance_ids)
                )
                self.pending_free_requests[request_id] = free_request
            else:
                logger.warning(f"No resources to free for {request_id}")
        else:
            logger.info(f"No monitoring pending, freeing resources: {request_id}")
            self.request_free_stage_resource(job_id, stage_id, filter_ecs_instance_ids)

    def start(self):
        asyncio.create_task(self._process_loop())

    async def _process_loop(self):
        self.ecs_instances = await self.aliyun_client.async_describe_instances(
            filter_scheduler_id=self.scheduler_instance_id
        )
        await asyncio.gather(
            *[
                self.shared_pool.async_add_ecs_instance(ecs_instance, self.ecs_tracker)
                for ecs_instance in self.ecs_instances.values()
            ]
        )
        await self._prepare_shared_pool()
        logger.info("=====shared pool prepared, starting ECSManager process loop========")
        while True:
            try:
                # Wait for event to be set, timeout is 10 seconds (as a fallback check mechanism)
                await asyncio.wait_for(self.new_request_event.wait(), timeout=10)
                # Clear event state, prepare for next notification
                self.new_request_event.clear()
            except asyncio.TimeoutError:
                logger.debug("ECSManager waiting for new resource request timed out, checking requests...")
            except Exception as e:
                logger.exception(f"ECSManager encountered an error while waiting for new resource request: {e}")
                raise
            await self._check_and_process_requests()
            if self.config.enable_resource_monitor:
                await self._process_resource_monitoring()
            await self._free_stage_resource()

    async def _prepare_shared_pool(self):
        if self.config.enable_scope_policy:
            logger.info("SCOPE policy enabled, shared pool preparation processed in Shaper")
            return
        if not self.shared_pool.prepared and self.config.enable_shared_pool_prepare:
            await self.shared_pool.prepare(self.aliyun_client)
            self.ecs_instances = await self.aliyun_client.async_describe_instances(
                filter_scheduler_id=self.scheduler_instance_id
            )
            await asyncio.gather(
                *[
                    self.shared_pool.async_add_ecs_instance(ecs_instance, self.ecs_tracker)
                    for ecs_instance in self.ecs_instances.values()
                ]
            )

    async def _schedule_next_check(self, wait_seconds: float, request_id: str):
        """Wait for specified time and then trigger resource check event"""
        try:
            logger.debug(f"Scheduling next resource check for request {request_id} in {wait_seconds} seconds")
            await asyncio.sleep(wait_seconds)
            # Set event, this will trigger the check in _process_loop
            self.new_request_event.set()
            logger.debug(f"Resource check event set for request {request_id}")
        except Exception as e:
            logger.exception(f"Error scheduling next resource check for request {request_id}: {e}")
            raise

    async def _check_and_process_requests(self):
        while True:
            rr, pred_start_timestamp = self.rr_pq.pop_rr()
            if rr is None:
                logger.debug("No resource request, waiting...")
                return
            now = time.time()
            start_after_ms = (pred_start_timestamp - now) * 1000
            logger.debug(
                f"Checking resource request {rr.request_id} with pred_start_timestamp {pred_start_timestamp}, now {now}, start_after_ms {start_after_ms}"
            )

            if start_after_ms > self.config.cold_start_time:
                # Resource preparation time not reached, re-add to queue
                self.rr_pq.readd_rr(rr)
                wait_time = min((start_after_ms - self.config.cold_start_time) / 1000, 30)
                # Wait for a period before checking again
                asyncio.create_task(self._schedule_next_check(wait_time, rr.request_id))
                return
            else:
                logger.info(f"Processing resource request: {rr}")
                if self.config.enable_cold_start_aware:
                    rr = self.cold_start_aware_reoptimization(rr)
                asyncio.create_task(self._resource_request_task(rr))

    def cold_start_aware_reoptimization(self, rr: ResourceRequest) -> ResourceRequest:
        """
        If stage is an early stage or already delayed, prefer to use the ECS instance type with the most quantity in the shared pool for resource allocation.
        """
        duration_after_request_ms = (time.time() - rr.request_timestamp) * 1000
        is_early_stage = duration_after_request_ms < self.config.cold_start_time
        if is_early_stage:
            logger.info("Stage is cold start sensitive, optimize: using shared pool ECS types")
            rr.resource = ResourceRequest.Resource(
                count=rr.resource.count,
                ecs_instance_type=self.get_shared_pool_mostly_ecs_type(),
            )
        return rr

    async def _process_resource_monitoring(self):
        """Process resource monitoring requests"""
        while True:
            monitoring_request = self.monitoring_queue.process_request()
            if monitoring_request is None:
                logger.debug("No resource monitoring request, waiting...")
                return

            logger.info(f"Processing resource monitoring request: {monitoring_request.request_id}")
            asyncio.create_task(self._resource_monitoring_task(monitoring_request))

    async def _resource_monitoring_task(self, request: ResourceMonitorRequest):
        logger.info(f"Starting resource monitoring collection for {request.request_id}")
        request.status = ResourceMonitorRequestStatus.IN_PROGRESS

        # Call each ECS instance's collect_monitor_file method for monitoring data collection
        tasks = [
            ecs_instance.collect_monitor_file(request.job_name, request.stage_id)
            for ecs_instance in request.monitor_ecs_instance
        ]
        _ = await asyncio.gather(*tasks, return_exceptions=True)

        logger.info("Successfully collected resource monitoring data")

        # Mark request as completed
        request.status = ResourceMonitorRequestStatus.COMPLETED
        self.monitoring_queue.complete_request(request.request_id)

        # Check if there are pending free requests
        pending_free = self.pending_free_requests.pop(request.request_id, None)
        if pending_free:
            logger.info(f"Resource monitoring completed, now freeing resources for {request.request_id}")
            self.free_rr_queue.add_request(pending_free)
            self.new_request_event.set()

    async def _resource_request_task(self, rr: ResourceRequest):
        alloc_type = self.AllocType.DEDICATED | self.AllocType.SHARED

        if self.config.enable_scope_policy:
            # SCOPE only uses shared pool
            alloc_type = self.AllocType.SHARED

        alloc_result = await self._try_alloc_resource(rr, alloc_type)
        logger.debug(f"Alloc result for request {rr.request_id}: {alloc_result.alloc_instances}")

        if alloc_result.success:
            logger.info(f"[SUCCESS] Resource allocation succeeded for request {rr.request_id}")
            self.rr_instances.setdefault(rr.request_id, []).extend(alloc_result.alloc_instances.keys())
            self.bind_timestamp[rr.request_id] = time.time()
            self.ecs_instances.update(alloc_result.alloc_instances)
            logger.debug(f"After rr{rr.request_id} allocation, rr_instances {self.rr_instances}")
            logger.debug(f"After rr{rr.request_id} allocation, ecs_instances {self.ecs_instances}")
            instance_ids = list(alloc_result.alloc_instances.keys())
            self._write_alloc_notify(rr.job_id, rr.stage_id, instance_ids)
            resp = await self.scheduler_grpc_client.revive_offers()
            logger.info(f"Called revive_offers for request {rr.request_id}, response: {resp}")
        elif AllocResult.ResultType.AllocFailed in alloc_result.result_type:
            logger.error(f"Resource allocation failed for request {rr.request_id}")
            # TODO: Put back?
        elif AllocResult.ResultType.NoAlloc == alloc_result.result_type:
            logger.warning(f"No resources available for request {rr.request_id}, will retry later")
            # TODO: Put back and retry?
        else:
            logger.error(
                f"Resource allocation failed for request {rr.request_id} with unknown result type {alloc_result.result_type}"
            )

    async def _try_alloc_resource(self, rr, alloc_type: AllocType) -> AllocResult:
        shared_alloc_result = AllocResult()
        dedicated_alloc_result = AllocResult()

        if self.AllocType.SHARED in alloc_type:
            shared_alloc_result = await self.shared_pool.alloc_resource(rr, self.ecs_tracker)
            if AllocResult.ResultType.AllocFailed in shared_alloc_result.result_type:
                logger.error(f"ECSManager try_alloc_resource: {rr.request_id} failed to allocate shared resource")
                return shared_alloc_result
            logger.debug(
                f"ECSManager try_alloc_resource: {rr.request_id} allocated shared resource: {shared_alloc_result}"
            )
        if shared_alloc_result.success:
            return shared_alloc_result
        if self.AllocType.DEDICATED in alloc_type:
            dedicated_alloc_result = await self.dedicated_pool.try_alloc_resource(
                rr, self.aliyun_client, self.ecs_tracker
            )
            if AllocResult.ResultType.AllocFailed in dedicated_alloc_result.result_type:
                logger.error(f"ECSManager try_alloc_resource: {rr.request_id} failed to allocate dedicated resource")
                return dedicated_alloc_result
            logger.debug(
                f"ECSManager try_alloc_resource: {rr.request_id} allocated dedicated resource: {dedicated_alloc_result}"
            )
        return AllocResult.merge([shared_alloc_result, dedicated_alloc_result])

    def unbind_stage_resource(self, job_id: str, stage_id: int) -> tuple[list[str], list[str]]:
        request_id = f"{job_id}:{stage_id}"
        logger.info(f"ECSManager unbind_stage_resource: {request_id}")
        ecs_instance_ids = self.rr_instances.pop(request_id, None)
        bind_timestamp = self.bind_timestamp.pop(request_id, None)
        if ecs_instance_ids is None:
            logger.warning(f"ECSManager unbind_stage_resource: {request_id} not found in rr_instances")
            return [], []
        logger.debug(f"ECSManager unbind_stage_resource: {request_id} ecs_instance_ids: {ecs_instance_ids}")
        shared_instance_ids, dedicated_instance_ids = self.divide_instance_ids_by_pool(ecs_instance_ids)
        logger.debug(
            f"ECSManager unbind_stage_resource: {request_id} shared_instance_ids: {shared_instance_ids}, dedicated_instance_ids: {dedicated_instance_ids}"
        )
        for ecs_instance_id in shared_instance_ids:
            ecs_instance = self.ecs_instances.get(ecs_instance_id)
            if ecs_instance is None:
                raise ValueError(
                    f"unbind_stage_resource: shared ECS instance {ecs_instance_id} not found in ecs_instances"
                )
            if self.shared_pool.unbind_resource(ecs_instance_id, ecs_tracker=self.ecs_tracker):
                logger.debug(
                    f"ECSManager unbind_stage_resource: {request_id} unbound shared instance {ecs_instance_id}"
                )
        self.rr_unbind_instances.setdefault(request_id, []).extend(shared_instance_ids)

        for ecs_instance_id in dedicated_instance_ids:
            ecs_instance = self.ecs_instances.get(ecs_instance_id)
            if ecs_instance is None:
                raise ValueError(
                    f"unbind_stage_resource: dedicated ECS instance {ecs_instance_id} not found in ecs_instances"
                )
            if self.dedicated_pool.unbind_resource(ecs_instance_id, ecs_tracker=self.ecs_tracker):
                logger.debug(
                    f"ECSManager unbind_stage_resource: {request_id} unbound dedicated instance {ecs_instance_id}"
                )
        self.rr_unbind_instances.setdefault(request_id, []).extend(dedicated_instance_ids)
        return shared_instance_ids, dedicated_instance_ids

    def request_free_stage_resource(self, job_id: str, stage_id: int, filter_ecs_instance_ids: set[str]):
        fs_rr_id = f"{job_id}:{stage_id}"
        free_instance_ids = self.rr_unbind_instances.pop(fs_rr_id, [])
        if not free_instance_ids:
            logger.warning(f"ECSManager request_free_stage_resource: {fs_rr_id} has no bound resources to free")
            return
        # Ensure not to delete the scheduler instance
        free_instance_ids = self.instance_ids_without_scheduler(free_instance_ids)
        # dedicated pool free
        _, dedicated_instance_ids = self.divide_instance_ids_by_pool(free_instance_ids)
        logger.debug(
            f"ECSManager request_free_stage_resource: {fs_rr_id} dedicated_instance_ids to free: {dedicated_instance_ids}, filter_ecs_instance_ids: {filter_ecs_instance_ids}"
        )
        dedicated_remove_instance_ids = [eid for eid in dedicated_instance_ids if eid not in filter_ecs_instance_ids]
        logger.debug(
            f"ECSManager request_free_stage_resource: {fs_rr_id} dedicated_remove_instance_ids to free: {dedicated_remove_instance_ids}"
        )
        if dedicated_remove_instance_ids:
            logger.info(
                f"ECSManager request_free_stage_resource: {fs_rr_id} freeing dedicated instances {dedicated_remove_instance_ids}"
            )
            self.free_rr_queue.add_request(FreeStageResourceRequest(job_id, stage_id, dedicated_remove_instance_ids))
        self.new_request_event.set()

    async def _free_stage_resource(self):
        while True:
            fs_rr = self.free_rr_queue.get_request()
            if fs_rr is None:
                logger.debug("No free stage resource request, waiting...")
                return
            if not fs_rr.free_instance_ids:
                logger.debug(f"ECSManager _free_stage_resource: {fs_rr} has no free instance ids")
                continue
            await self.aliyun_client.delete_instances_by_id_async(fs_rr.free_instance_ids)
            for instance_id in fs_rr.free_instance_ids:
                self.dedicated_pool.remove_ecs_instance(instance_id, self.ecs_tracker)
                self.shared_pool.remove_ecs_instance(instance_id, self.ecs_tracker)

    def instance_ids_without_scheduler(self, instance_ids: list[str]) -> list[str]:
        return [instance_id for instance_id in instance_ids if instance_id != self.scheduler_instance_id]

    def divide_instance_ids_by_pool(self, instance_ids: list[str]) -> tuple[list[str], list[str]]:
        in_shared = []
        in_dedicated = []
        for instance_id in instance_ids:
            if instance_id == self.scheduler_instance_id:
                logger.info(f"Instance {instance_id} is the scheduler instance, skipping pool division")
                continue

            if instance_id not in self.ecs_instances:
                logger.warning(f"Instance {instance_id} not found in ecs_instances during pool division")
                continue

            if self.shared_pool.in_pool(instance_id):
                in_shared.append(instance_id)
            elif self.dedicated_pool.in_pool(instance_id):
                in_dedicated.append(instance_id)
            else:
                logger.warning(f"Instance {instance_id} not found in any pool during pool division")

        return in_shared, in_dedicated

    def instance_scheduled(self, job_id: str, stage_id: int, instance_id: str):
        """Check if instance has been scheduled"""
        self.ecs_tracker.track_event(
            ECSEventType.SCHEDULED,
            instance_id,
            job_id=job_id,
            stage_id=stage_id,
            details=f"Instance scheduled for request {job_id}:{stage_id}",
        )
