import asyncio
import csv
import os
import time
from typing import Optional
from loguru import logger
from common.bs_config import BSConfig
from common.job_info import JobInfo, SubmitMode
from common.recommend_policy import RecommendPolicy
from common.stage_operators import OperatorMetric, StageOperators
from common.tracker import RecommendPolicyTracker, RecommendResourceTracker, RecommendType
from predict_model.model_manager import initialize_model_manager
from resource_manager.ecs_tracker import ECSEventType
from scheduler.common.job_state import JobStateUpdateResult, ScheduleJobState
from scheduler.common.stage_resource import StageResource
from resource_manager.ecs_manager import ECSManager, ResourceRequest
from resource_manager.executor_manager import ExecutorManager
from scheduler.moo_scheduler.t2_moo import TwoTierUDAOMOOProblem
from scheduler.moo_scheduler.t3_moo import ThreeTierUDAOMOOProblem
from scheduler.moo_scheduler.udao_moo import VMResourceAllocationProblemUDAO
from server_resource.vm_type import get_idx_by_vm_type_name, get_vm_types, get_vm_types_idx
from scheduler.moo_scheduler.nsga_moo import VMResourceAllocationProblem
from proto.brain_server_pb2 import SchedulePolicy  # type: ignore


class MOOScheduler:
    class AsyncRecommendJob:
        def __init__(self, job_id: str, need_update_op_card: bool, source: str):
            self.job_id = job_id
            self.need_update_op_card = need_update_op_card
            self.source: str = source

        def __repr__(self):
            return f"AsyncRecommendJob(job_id={self.job_id}, need_update_op_card={self.need_update_op_card}, source={self.source})"

    def __init__(self, config: BSConfig, ecs_manager: ECSManager):
        self.config = config
        # job_id -> ScheduleJobState
        self.jobs_state = dict[str, ScheduleJobState]()

        # {benchmark_name}_{query_name} -> prep_job_id
        self.prep_jobs_id_from_name = dict[str, str]()
        # job_id -> prep_job_id
        self.prep_jobs_id = dict[str, str]()

        self.vm_types = get_vm_types(config)
        self.vm_types_idx = get_vm_types_idx()
        self.user_preferences = 0.5

        self.need_vm_count_notify_file = "/tmp/need_vm_count_notify.csv"
        self._init_notify_files()
        self.recommend_resource_tracker_dir = config.run_data_dir / "recommend_resource_tracker"
        self.recommend_resource_tracker = RecommendResourceTracker(self.recommend_resource_tracker_dir)
        self.ecs_manager = ecs_manager

        self.shap_cnt = 0
        self.moo_scheduler_process_loop_start()

        initialize_model_manager(config)

        self.pending_async_recommend_jobs: asyncio.Queue[MOOScheduler.AsyncRecommendJob] = asyncio.Queue()

    def moo_scheduler_process_loop_start(self):
        asyncio.create_task(self._moo_scheduler_process_loop())
        if self.config.enable_async_recommend:
            asyncio.create_task(self._async_job_recommend())

    async def _async_job_recommend(self):
        """
        Asynchronously recommend resources for remaining stages
        """
        while True:
            try:
                # Get job to be asynchronously recommended from the queue
                async_recommend_job = await self.pending_async_recommend_jobs.get()
                job_id = async_recommend_job.job_id

                logger.info(
                    f"[Async Job Recommend] Starting async resource recommendation for job {async_recommend_job}"
                )

                job_state = self.jobs_state.get(job_id)
                if job_state is None:
                    logger.warning(
                        f"[Async Job Recommend] Job {job_id} not found in jobs_state, skipping async recommend"
                    )
                    continue

                job_info = job_state.job_info
                if job_info.is_success_job():
                    logger.info(f"[Async Job Recommend] Job {job_id} already completed, skipping async recommend")
                    continue
                num_stages = job_info.get_num_stages()

                # Execute full MOO solving
                self.recommend_resource_tracker.start_record(job_id, job_info.job_record_name, RecommendType.UPDATE)

                if self.config.enable_new_resource_plan and (
                    (not job_state.first_recommendation_completed) or async_recommend_job.need_update_op_card
                ):
                    logger.info(
                        "[Async Job Recommend] MOOScheduler update_job_resource(1) multi-objective optimization"
                    )
                    recommend_policy_tracker = self._moo_solve(
                        job_info, job_state, need_update_op_card=async_recommend_job.need_update_op_card
                    )
                    logger.info(
                        "[Async Job Recommend] MOOScheduler update_job_resource(3) updating JobState's recommend resource"
                    )
                    best_policy = recommend_policy_tracker.chosen_policy
                    if best_policy is None:
                        raise ValueError("No best policy found.")

                    new_job_state = ScheduleJobState(self.config, job_id=job_info.job_id, job_info=job_info)
                    new_job_state.recommend_resource = {
                        stage_id: StageResource(
                            vm_count=best_policy.vm_counts[stage_id],
                            vm_spec_idx=best_policy.vm_specs_idx[stage_id],
                            vm_spec_name=best_policy.vm_specs_name[stage_id],
                        )
                        for stage_id in best_policy.vm_counts.keys()
                    }
                    new_job_state.stage_predict_execution_time = best_policy.stage_predict_execution_time
                    new_job_state.stage_predict_start_times = best_policy.stage_predict_start_times
                    new_job_state.request_timestamp = job_state.request_timestamp
                logger.info(
                    f"job_state recommend_resource: {job_state.recommend_resource}, first_recommendation_completed: {job_state.first_recommendation_completed}"
                )
                use_new_resource_plan = self.config.enable_new_resource_plan and (
                    not job_state.first_recommendation_completed
                    or (
                        async_recommend_job.need_update_op_card
                        and self.ecs_manager.need_update_job_resource(job_state, new_job_state)
                    )
                )

                logger.info(
                    f"[Async Job Recommend] MOOScheduler update_job_resource(4) updating resources in ECSManager, use_new_resource_plan: {use_new_resource_plan}"
                )

                for stage_id in range(1, num_stages + 1):
                    if job_info.is_success_stage(stage_id):
                        logger.info(
                            f"[Async Job Recommend] Stage {stage_id} is already success, skipping resource update."
                        )
                        continue
                    if job_info.is_leaf_stage(stage_id):
                        logger.info(f"[Async Job Recommend] Stage {stage_id} is leaf stage, skipping resource update.")
                        continue

                    if use_new_resource_plan:
                        recommend_stage_resource, predict_start_time = self._get_stage_recommend_result(
                            job_info, best_policy, stage_id
                        )

                        logger.info(
                            f"[Async Job Recommend] TRY Updating resource for job {job_id}, stage {stage_id} to {recommend_stage_resource}, predict_start_time {predict_start_time}"
                        )
                        # Update recommended resources and predicted start time
                        if job_state.first_recommendation_completed:
                            update_result = self.ecs_manager.update_stage_rr(
                                job_id=job_id,
                                stage_id=stage_id,
                                pred_start_time=predict_start_time,
                                resource=ResourceRequest.Resource(
                                    ecs_instance_type=recommend_stage_resource.vm_spec_name,
                                    count=recommend_stage_resource.vm_count,
                                ),
                            )
                            self.jobs_state[job_id].recommend_resource[stage_id] = StageResource(
                                vm_count=update_result.vm_count,
                                vm_spec_idx=self.vm_types_idx[update_result.vm_spec_name],
                                vm_spec_name=update_result.vm_spec_name,
                            )
                        else:
                            # On first recommendation, request resources directly
                            logger.info(
                                f"[Async Job Recommend] First recommendation, requesting resource for job {job_id}, stage {stage_id}"
                            )
                            self.ecs_manager.request_resource(
                                job_id=job_id,
                                stage_id=stage_id,
                                pred_start_time=predict_start_time,
                                request_timestamp=job_state.request_timestamp,
                                resource=ResourceRequest.Resource(
                                    ecs_instance_type=recommend_stage_resource.vm_spec_name,
                                    count=recommend_stage_resource.vm_count,
                                ),
                                realloc=False,
                            )
                            self.jobs_state[job_id].stage_predict_execution_time[stage_id] = (
                                best_policy.stage_predict_execution_time[stage_id]
                            )
                            self.jobs_state[job_id].stage_predict_start_times[stage_id] = (
                                best_policy.stage_predict_start_times[stage_id]
                            )
                            self.jobs_state[job_id].request_timestamp = job_state.request_timestamp

                            self.jobs_state[job_id].recommend_resource[stage_id] = StageResource(
                                vm_count=recommend_stage_resource.vm_count,
                                vm_spec_idx=self.vm_types_idx[recommend_stage_resource.vm_spec_name],
                                vm_spec_name=recommend_stage_resource.vm_spec_name,
                            )
                    else:
                        recommend_stage_resource = job_state.recommend_resource[stage_id]
                        predict_start_time = job_state.stage_predict_start_times.get(stage_id)
                        if predict_start_time is None:
                            raise ValueError(
                                f"[Async Job Recommend] Predict start time for job {job_id}, stage {stage_id} is None."
                            )
                        logger.info(
                            f"[Async Job Recommend] Only updating predicted start time for job {job_id}, stage {stage_id} to {predict_start_time}"
                        )
                        # Only update predicted start time
                        update_result = self.ecs_manager.update_stage_rr(
                            job_id=job_id,
                            stage_id=stage_id,
                            pred_start_time=predict_start_time,
                            resource=None,
                        )
                        self.jobs_state[job_id].recommend_resource[stage_id] = StageResource(
                            vm_count=update_result.vm_count,
                            vm_spec_idx=self.vm_types_idx[update_result.vm_spec_name],
                            vm_spec_name=update_result.vm_spec_name,
                        )
                if self.config.enable_new_resource_plan and async_recommend_job.need_update_op_card:
                    self.recommend_resource_tracker.end_record(job_id, recommend_policy_tracker)

                logger.info(f"[Async Job Recommend] Completed async resource recommendation for job {job_id}")
                self.jobs_state[job_id].finish_first_recommendation()

            except Exception as e:
                logger.error(f"Error in async job init recommend: {e}", exc_info=True)
                await asyncio.sleep(1)

    async def _moo_scheduler_process_loop(self):
        while True:
            await asyncio.sleep(5)
            if self.config.stage_runtime_check:
                self._check_processing_stages()
            await self._shared_pool_shaper()

    def _check_processing_stages(self):
        logger.info("MOOScheduler checking processing stages for predicted completion")
        now = time.time()
        for job_id, schedule_job_state in self.jobs_state.items():
            job_info = schedule_job_state.job_info
            if job_info.is_success_job():
                continue
            if not schedule_job_state.first_recommendation_completed:
                logger.warning(f"Job {job_id} has not completed first recommendation, skipping processing stage check")
                continue
            has_update = False
            for stage_id in schedule_job_state.job_info.stages.keys():
                if job_info.is_success_stage(stage_id):
                    continue

                rq_ts = schedule_job_state.request_timestamp
                if not rq_ts:
                    logger.warning(f"Job {job_id} has no request_timestamp, cannot check processing stages")
                    continue
                stage_pred_start_time = schedule_job_state.stage_predict_start_times.get(stage_id, None)
                if stage_pred_start_time is None:
                    logger.warning(
                        f"Job {job_id}, stage {stage_id} has no predicted start time, cannot check processing stages"
                    )
                    continue
                stage_pred_execution_time = schedule_job_state.stage_predict_execution_time.get(stage_id)
                if not stage_pred_execution_time:
                    logger.warning(
                        f"Job {job_id}, stage {stage_id} has no predicted execution time, cannot check processing stages"
                    )
                    continue
                pred_complete_timestamp = rq_ts + stage_pred_start_time / 1000 + stage_pred_execution_time / 1000
                if now > pred_complete_timestamp:
                    logger.info(
                        f"Job {job_id}, stage {stage_id} exceeded predicted completion time, updating resource request"
                    )
                    schedule_job_state.stage_predict_execution_time[stage_id] += 5000  # Add 5 seconds to predicted execution time
                    has_update = True
            if not has_update:
                continue
            schedule_job_state = self.ecs_manager.estimate_stage_cold_start_time(schedule_job_state)
            schedule_job_state.estimate()
            for stage_id in schedule_job_state.job_info.stages.keys():
                if job_info.is_success_stage(stage_id):
                    continue
                stage_pred_start_time = schedule_job_state.stage_predict_start_times.get(stage_id)
                logger.info(
                    f"Updating resource request for job {job_id}, stage {stage_id}, new predicted start time: {stage_pred_start_time} ms"
                )
                self.ecs_manager.update_stage_rr(job_id, stage_id, pred_start_time=stage_pred_start_time, resource=None)

            # Resources have been bound but schedule request for realloc has never arrived
            # TODO(fix): Currently unstable, need analyze support later
            if self.config.enable_idle_realloc:
                for stage_id in schedule_job_state.job_info.stages.keys():
                    rr_id = f"{job_id}:{stage_id}"
                    if stage_id in job_info.scheduled_stages:
                        continue
                    bind_ts = self.ecs_manager.bind_timestamp.get(rr_id, None)
                    if bind_ts is None:
                        continue

                    now_ts = time.time()
                    if now_ts - bind_ts > self.config.wait_scheduled_time_threshold:
                        logger.warning(
                            f"Job {job_id}, stage {stage_id} has bound resources for too long without scheduling, triggering realloc"
                        )
                        self.ecs_manager.realloc_resource_request(job_id, stage_id)

    async def _shared_pool_shaper(self):
        """
        Shared pool size adjustment
        """
        self.shap_cnt += 1
        target_size = 0
        for job_id, schedule_job_state in self.jobs_state.items():
            if schedule_job_state.job_info.is_success_job():
                if self.ecs_manager.shared_pool.get_shared_pool_size() > 0:
                    # TODO: Assume only single job
                    logger.info(
                        f"MOOScheduler SCOPE shared pool job {job_id} is success, free all shared pool resources."
                    )
                    self.ecs_manager.allow_free_all_resources()
                    await self.ecs_manager.shap_shared_pool(0, self.shap_cnt)
                    logger.info(f"============FREE ALL shared pool resources for job {job_id}==========")
                return
            if self.config.enable_scope_policy:
                job_remain_count = schedule_job_state.get_remaining_max_dop()
                if job_remain_count is None:
                    logger.warning(
                        f"MOOScheduler SCOPE shared pool job {job_id} remain count is None, may be due to recommend did not complete."
                    )
                    continue
                logger.debug(f"MOOScheduler SCOPE shared pool job {job_id} remain count: {job_remain_count}")
                target_size += job_remain_count

        if self.config.enable_shared_pool_prepare:
            prepare_resource = self.config.load_prepare_config()
            prepare_size = sum(stage_vm_count for stage_vm_count in prepare_resource.values())
            target_size = max(target_size, prepare_size)
            logger.info(f"MOOScheduler shared pool prepare size: {prepare_size}, target size set to {target_size}, ")
        for_prepare = self.config.enable_shared_pool_prepare and not (self.ecs_manager.shared_pool.prepared)
        if for_prepare and not self.config.enable_scope_policy:
            logger.debug("SCOPE policy is disabled, preparing shared pool without Shaper.")
            return
        await self.ecs_manager.shap_shared_pool(target_size, self.shap_cnt, for_prepare)

    def _init_notify_files(self):
        """Initialize notification files"""
        if not os.path.exists(self.need_vm_count_notify_file):
            with open(self.need_vm_count_notify_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["job_id", "vm_count"])

    def _write_need_vm_count_notify(self, job_id: str, need_vm_count: int):
        """Append executor registration information to CSV file"""
        try:
            with open(self.need_vm_count_notify_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([job_id, need_vm_count])

            logger.info(f"Recorded need VM count notify: job_id={job_id}, need_vm_count={need_vm_count}")
        except Exception as e:
            logger.error(f"Failed to write need VM count notify: {e}")

    def get_job_submit_mode(self, job_id: str) -> SubmitMode:
        job_state = self.jobs_state.get(job_id)
        if job_state is None:
            raise ValueError(f"Job {job_id} not found.")
        return job_state.job_info.submit_context.submit_mode

    def submit_job(self, job_info: JobInfo):
        submit_mode = job_info.submit_context.submit_mode
        match submit_mode:
            case SubmitMode.PREPARE:
                self.prep_jobs_id_from_name[job_info.job_record_name] = job_info.job_id
            case SubmitMode.COLLECT:
                pred_job_id = self.prep_jobs_id_from_name.get(job_info.job_record_name)
                if pred_job_id is None:
                    raise ValueError(f"Prepared job not found for {job_info.job_record_name}")
                self.prep_jobs_id[job_info.job_id] = pred_job_id
            case SubmitMode.EXECUTE:
                pass
            case _:
                raise ValueError(f"Unsupported submit mode: {submit_mode}")
        self.jobs_state[job_info.job_id] = ScheduleJobState(self.config, job_id=job_info.job_id, job_info=job_info)
        logger.info(f"MOOScheduler submitted job: {job_info.job_id}, mode: {submit_mode}")

    # Based on the recommended ideal resources, perform actual executor scheduling
    def schedule_stage(
        self,
        job_id,
        stage_id,
        executor_manager: ExecutorManager,
        ecs_manager: ECSManager,
    ) -> list[SchedulePolicy]:
        logger.info(f"MOOScheduler scheduling stage, job_id: {job_id}, stage_id: {stage_id}")
        job_state = self.jobs_state[job_id]

        if job_state is None:
            raise ValueError(f"Job {job_id} not found.")
        stage_resource: StageResource = self.jobs_state[job_id].recommend_resource[stage_id]

        if stage_id not in job_state.job_info.schedule_requested_stages:
            schedule_requested_time = time.time()
            logger.info(
                f"Recording schedule requested time for job {job_id}, stage {stage_id} at {schedule_requested_time}"
            )
            job_state.job_info.schedule_requested_stages[stage_id] = schedule_requested_time

        if stage_resource is None:
            logger.warning(f"Stage resource is None, recommending resource for job {job_id}")
            self.recommend_job_resource(job_id, ecs_manager)

        logger.debug(f"stage resource: {stage_resource}")

        schedule_policy: list[SchedulePolicy] = []
        stage = job_state.job_info.get_stage_info(stage_id)
        job_state.job_info.update_stage_to_scheduled(stage_id)
        if stage is None:
            raise ValueError(f"Stage {stage_id} not found in job {job_id}.")
        ecs_manager.ecs_tracker.track_event(
            ECSEventType.SCHEDULED_REQUESTED,
            instance_id=None,
            job_id=job_id,
            stage_id=stage_id,
            details=f"Scheduling requested for job {job_id}, stage {stage_id} with resource {stage_resource}",
        )
        actual_vm_spec_name = ""
        actual_vm_count = 0
        for i in range(stage.stage_partitions):
            match_result = executor_manager.match_executor(job_id, stage_id, task_idx=i)
            if match_result:
                actual_vm_spec_name = match_result.ecs_instance_type
                actual_vm_count += 1
            schedule_policy.append(
                SchedulePolicy(
                    stage_id=stage_id,
                    # TODO: Clarify the meaning of task_id
                    task_id=i,
                    executor_id=match_result.executor_id if match_result else None,
                )
            )
        job_state.job_info.stage_actual_vm_spec_names[stage_id] = actual_vm_spec_name
        job_state.job_info.stage_actual_vm_counts[stage_id] = actual_vm_count

        no_executor_task_ids = [task.task_id for task in schedule_policy if task.executor_id is None]
        if no_executor_task_ids:
            logger.warning(
                f"MOOScheduler schedule_stage: No executor found for job {job_id}, stage {stage_id}, task_ids: {no_executor_task_ids}"
            )
        else:
            ref_instances = self.ecs_manager.get_ecs_instances_by_rr(f"{job_id}:{stage_id}")
            for ref_instance in ref_instances:
                ref_instance_id = ref_instance.instance_id
                self.ecs_manager.add_ecs_instance_ref(
                    instance_id=ref_instance_id,
                    rr_id=f"{job_id}:{stage_id}",
                )

        return schedule_policy

    def prepare_job_resource(self, job_id: str, ecs_manager: ECSManager):
        job_info: JobInfo = self.jobs_state[job_id].job_info
        num_stages = job_info.get_num_stages()
        submit_context = job_info.submit_context

        if submit_context.submit_mode != SubmitMode.PREPARE:
            logger.error(f"Job {job_id} is not in PREPARE mode, current mode: {submit_context.submit_mode}")
            raise ValueError(f"Job {job_id} is not in PREPARE mode, current mode: {submit_context.submit_mode}")

        request_timestamp = time.time()  # Current timestamp in seconds
        need_vm_count = 0
        for stage_id in range(1, num_stages + 1):
            rc = submit_context.resource_context
            crc = submit_context.custom_resource_configs
            if rc or crc:
                prep_vm_type = (
                    crc[stage_id].vm_type_name if crc and stage_id in crc else rc.vm_type_name if rc else None
                )
                prep_stage_vm_count = (
                    crc[stage_id].stage_vm_count if crc and stage_id in crc else rc.stage_vm_count if rc else 0
                )
                if prep_vm_type is None:
                    logger.error(f"prep_vm_type is None for job {job_id}, stage {stage_id}.")
                    raise ValueError(f"prep_vm_type is None for job {job_id}, stage {stage_id}.")
                need_vm_count += prep_stage_vm_count

                self.jobs_state[job_id].recommend_resource[stage_id] = StageResource(
                    vm_spec_idx=get_idx_by_vm_type_name(prep_vm_type),
                    vm_spec_name=prep_vm_type,
                    vm_count=prep_stage_vm_count,
                )

                ecs_manager.request_resource(
                    job_id=job_id,
                    stage_id=stage_id,
                    pred_start_time=0,
                    request_timestamp=request_timestamp,
                    resource=ResourceRequest.Resource(ecs_instance_type=prep_vm_type, count=prep_stage_vm_count),
                    realloc=False,
                )
            else:
                logger.error(
                    f"resource_context or custom_resource_configs is not set in the submit context for job {job_id}."
                )
                raise ValueError(
                    f"resource_context or custom_resource_configs is not set in the submit context for job {job_id}."
                )

        self._write_need_vm_count_notify(job_id, need_vm_count)
        self.jobs_state[job_id].dump()

    def _get_stage_recommend_result(
        self, job_info: JobInfo, best_policy: RecommendPolicy, stage_id: int
    ) -> tuple[StageResource, int]:
        """
        Returns the recommended StageResource and predicted start time for a given stage.

        Priority:
        1. If mock recommendation is enabled, return mock data or resource_context if present.
        2. Otherwise, use best_policy's recommendation, but override with resource_context if present.

        Args:
            job_info (JobInfo): The job information.
            best_policy (RecommendPolicy): The recommended policy.
            stage_id (int): The stage identifier.

        Returns:
            Tuple[StageResource, int]: The recommended resource and predicted start time.
        """
        rc = job_info.submit_context.resource_context

        if self.config.enable_mock_recommend:
            logger.debug("Using mock recommendation for stage resources.")
            mock_stage_predict_time = (stage_id - 1) * self.config.cold_start_time
            mock_vm_spec_name = "ecs.g8i.large" if stage_id % 2 == 0 else "ecs.g8i.xlarge"
            mock_vm_count = 1
            if rc and rc.vm_type_name and rc.stage_vm_count > 0:
                logger.debug("Overriding mock recommendation with resource_context.")
                return (
                    StageResource(
                        vm_spec_idx=get_idx_by_vm_type_name(rc.vm_type_name),
                        vm_spec_name=rc.vm_type_name,
                        vm_count=rc.stage_vm_count,
                    ),
                    mock_stage_predict_time,
                )
            logger.debug("Returning mock recommendation.")
            return (
                StageResource(
                    vm_spec_idx=get_idx_by_vm_type_name(mock_vm_spec_name),
                    vm_spec_name=mock_vm_spec_name,
                    vm_count=mock_vm_count,
                ),
                mock_stage_predict_time,
            )

        # Use best_policy recommendation, override with resource_context if present
        stage_resource, stage_predict_time = best_policy.get_stage_recommendation(stage_id)
        if rc and rc.vm_type_name and rc.stage_vm_count > 0:
            logger.debug("Overriding recommended resource with resource_context.")
            return (
                StageResource(
                    vm_spec_idx=get_idx_by_vm_type_name(rc.vm_type_name),
                    vm_spec_name=rc.vm_type_name,
                    vm_count=rc.stage_vm_count,
                ),
                stage_predict_time,
            )
        return stage_resource, stage_predict_time

    def _moo_solve(
        self,
        job_info: JobInfo,
        old_job_state: Optional[ScheduleJobState],
        need_update_op_card: bool,
        only_init_stage: bool = False,
    ) -> RecommendPolicyTracker:
        solver = self.config.moo_solver
        if solver == "nsga3":
            problem = VMResourceAllocationProblem(
                config=self.config,
                job_info=job_info,
                vm_types=self.vm_types,
                vm_types_idx=self.vm_types_idx,
                old_recommend_resource=old_job_state.recommend_resource if old_job_state else None,
                old_stage_predict_execution_time=old_job_state.stage_predict_execution_time if old_job_state else None,
            )
            logger.info("Using NSGA3 solver for resource recommendation.")
            moo_result = problem.solve()
        elif solver == "udao":
            problem = VMResourceAllocationProblemUDAO(
                config=self.config,
                job_info=job_info,
                vm_types=self.vm_types,
                vm_types_idx=self.vm_types_idx,
                old_job_state=old_job_state,
            )
            logger.info("Using UDAO solver for resource recommendation.")
            moo_result = problem.solve()
        elif solver == "two_tier_udao":
            problem = TwoTierUDAOMOOProblem(
                config=self.config,
                job_info=job_info,
                vm_types=self.vm_types,
                vm_types_idx=self.vm_types_idx,
                ecs_manager=self.ecs_manager,
                old_job_state=old_job_state,
                need_update_op_card=need_update_op_card,
                only_init_stage=only_init_stage,
                shared_pool_mostly_ecs_type=self.ecs_manager.get_shared_pool_mostly_ecs_type(),
            )
            logger.info("Using two_tier_udao solver for resource recommendation.")
            moo_result = problem.solve()
        elif solver == "t3":
            problem = ThreeTierUDAOMOOProblem(
                config=self.config,
                job_info=job_info,
                vm_types=self.vm_types,
                vm_types_idx=self.vm_types_idx,
                old_job_state=old_job_state,
                need_update_op_card=need_update_op_card,
                only_init_stage=only_init_stage,
                shared_pool_mostly_ecs_type=self.ecs_manager.get_shared_pool_mostly_ecs_type(),
            )
            logger.info("Using t3 solver for resource recommendation.")
            moo_result = problem.solve()
        else:
            raise ValueError(f"Unknown MOO solver: {solver}")

        recommend_policies = problem.result_to_policies(moo_result)
        logger.info("MOOScheduler recommend_job_resource(2) choosing best policy")
        best_policy = problem.choose_best_policy(moo_result)
        recommend_policy_tracker = RecommendPolicyTracker(recommend_policies)
        recommend_policy_tracker.set_best_policy(best_policy)
        return recommend_policy_tracker

    def recommend_job_resource(self, job_id, ecs_manager: ECSManager):
        """
        Recommends and allocates resources for a given job using multi-objective optimization.

        This method performs the following steps:
        1. Constructs a VM resource allocation problem for the job.
        2. Runs the solver algorithm to optimize resource allocation based on multiple objectives (e.g., cost and execution time).
        3. Selects the best resource allocation policy according to a computed score reflecting user preferences.
        4. Updates the job's recommended resource allocation for each stage.
        5. Requests the recommended resources from the ECSManager for each job stage.

        Args:
            job_id (str): The identifier of the job for which to recommend resources.
            ecs_manager (ECSManager): The ECSManager instance used to request resources.

        Side Effects:
            - Updates the `recommend_resource` attribute of the job's state.
            - Sends resource requests to the ECSManager for each stage of the job.

        Logging:
            - Logs progress and key steps in the recommendation and allocation process.
        """
        job_state = self.jobs_state[job_id]
        job_info = job_state.job_info
        self.recommend_resource_tracker.start_record(job_id, job_info.job_record_name, RecommendType.SUBMIT)
        if self.config.enable_async_recommend:
            # recommend only initial stages' resources first
            recommend_policy_tracker = self._moo_solve(job_info, None, True, only_init_stage=True)
        else:
            recommend_policy_tracker = self._moo_solve(job_info, None, True, only_init_stage=False)

        logger.info("MOOScheduler recommend_job_resource(3) updating JobState's recommend resource")
        request_timestamp = time.time()  # Current timestamp in seconds
        num_stages = job_info.get_num_stages()
        best_policy = recommend_policy_tracker.chosen_policy
        if best_policy is None:
            raise ValueError("No best policy found.")
        self.jobs_state[job_id].stage_predict_execution_time = best_policy.stage_predict_execution_time
        self.jobs_state[job_id].stage_predict_start_times = best_policy.stage_predict_start_times
        self.jobs_state[job_id].request_timestamp = request_timestamp

        for stage_id in range(1, num_stages + 1):
            if self.config.enable_async_recommend and not job_info.is_leaf_stage(stage_id):
                # During async recommendation, only initial stages will be allocated resources immediately
                continue
            recommend_stage_resource, predict_start_time = self._get_stage_recommend_result(
                job_info, best_policy, stage_id
            )

            self.jobs_state[job_id].recommend_resource[stage_id] = recommend_stage_resource
            if (self.config.enable_scope_policy or self.config.stage_level_recommendation) and (
                not job_info.stage_can_run(stage_id)
            ):
                predict_start_time = int(request_timestamp) + 1000000000  # Set a very large value, resources will be allocated when stage is scheduled
            # 4. Request resources from ECSManager
            logger.info("MOOScheduler recommend_job_resource(4) requesting resources from ECSManager")

            ecs_manager.request_resource(
                job_id=job_id,
                stage_id=stage_id,
                pred_start_time=predict_start_time,
                request_timestamp=request_timestamp,
                resource=ResourceRequest.Resource(
                    ecs_instance_type=recommend_stage_resource.vm_spec_name, count=recommend_stage_resource.vm_count
                ),
                realloc=False,
            )
        self.recommend_resource_tracker.end_record(job_id, recommend_policy_tracker)
        self.jobs_state[job_id].dump()
        if self.config.enable_async_recommend:
            # Asynchronously recommend resource plan for remaining stages
            self._async_update_job_resource(job_id, need_update=True, source="initial_recommend")

    def _async_update_job_resource(self, job_id: str, need_update: bool, source: str):
        """
        Asynchronously update job resource plan
        """
        async_recommend_job = MOOScheduler.AsyncRecommendJob(job_id, need_update_op_card=need_update, source=source)
        self.pending_async_recommend_jobs.put_nowait(async_recommend_job)

    def update_job_resource(self, job_id: str, ecs_manager: ECSManager, need_update: bool = False):
        job_state = self.jobs_state[job_id]
        job_info = job_state.job_info
        num_stages = job_info.get_num_stages()
        if self.config.enable_async_recommend:
            self._async_update_job_resource(job_id, need_update, source="update")
            return

        self.recommend_resource_tracker.start_record(job_id, job_info.job_record_name, RecommendType.UPDATE)
        if self.config.stage_level_recommendation or (self.config.enable_new_resource_plan and need_update):
            logger.info("MOOScheduler update_job_resource(1) multi-objective optimization")
            recommend_policy_tracker = self._moo_solve(job_info, job_state, need_update_op_card=False)
            logger.info("MOOScheduler update_job_resource(3) updating JobState's recommend resource")
            best_policy = recommend_policy_tracker.chosen_policy
            if best_policy is None:
                raise ValueError("No best policy found.")

            new_job_state = ScheduleJobState(self.config, job_id=job_info.job_id, job_info=job_info)
            new_job_state.recommend_resource = {
                stage_id: StageResource(
                    vm_count=best_policy.vm_counts[stage_id],
                    vm_spec_idx=best_policy.vm_specs_idx[stage_id],
                    vm_spec_name=best_policy.vm_specs_name[stage_id],
                )
                for stage_id in best_policy.vm_counts.keys()
            }
            new_job_state.stage_predict_execution_time = best_policy.stage_predict_execution_time
            new_job_state.stage_predict_start_times = best_policy.stage_predict_start_times
            new_job_state.request_timestamp = job_state.request_timestamp

        if self.config.stage_level_recommendation:
            use_new_resource_plan = True
        else:
            use_new_resource_plan = (
                self.config.enable_new_resource_plan
                and need_update
                and ecs_manager.need_update_job_resource(job_state, new_job_state)
            )

        logger.info("MOOScheduler update_job_resource(4) updating resources in ECSManager")

        for stage_id in range(1, num_stages + 1):
            if job_info.is_success_stage(stage_id):
                logger.info(f"Stage {stage_id} is already success, skipping resource update.")
                continue
            if use_new_resource_plan:
                recommend_stage_resource, predict_start_time = self._get_stage_recommend_result(
                    job_info, best_policy, stage_id
                )

                if self.config.stage_level_recommendation and (not job_info.stage_can_run(stage_id)):
                    continue
                logger.info(
                    f"TRY Updating resource for job {job_id}, stage {stage_id} to {recommend_stage_resource}, predict_start_time {predict_start_time}"
                )
                # Update recommended resources and predicted start time
                update_result = ecs_manager.update_stage_rr(
                    job_id=job_id,
                    stage_id=stage_id,
                    pred_start_time=predict_start_time,
                    resource=ResourceRequest.Resource(
                        ecs_instance_type=recommend_stage_resource.vm_spec_name, count=recommend_stage_resource.vm_count
                    ),
                )
            else:
                if self.config.enable_scope_policy and (not job_info.stage_can_run(stage_id)):
                    continue
                recommend_stage_resource = job_state.recommend_resource[stage_id]
                predict_start_time = job_state.stage_predict_start_times.get(stage_id)
                if predict_start_time is None:
                    raise ValueError(f"Predict start time for job {job_id}, stage {stage_id} is None.")
                logger.info(
                    f"Only updating predicted start time for job {job_id}, stage {stage_id} to {predict_start_time}"
                )
                # Only update predicted start time
                update_result = ecs_manager.update_stage_rr(
                    job_id=job_id,
                    stage_id=stage_id,
                    pred_start_time=predict_start_time,
                    resource=None,
                )
            self.jobs_state[job_id].recommend_resource[stage_id] = StageResource(
                vm_count=update_result.vm_count,
                vm_spec_idx=self.vm_types_idx[update_result.vm_spec_name],
                vm_spec_name=update_result.vm_spec_name,
            )
        if self.config.enable_new_resource_plan and need_update:
            self.recommend_resource_tracker.end_record(job_id, recommend_policy_tracker)

    def update_job_state_success_stage(
        self, job_id: str, stage_id: int, operator_metrics: Optional[dict[int, OperatorMetric]] = None
    ) -> JobStateUpdateResult:
        job_state: ScheduleJobState = self.jobs_state[job_id]
        if job_state is None:
            raise ValueError(f"Job {job_id} not found.")
        exist_stage_op_update_reached_threshold = job_state.update_stage_to_success(stage_id, operator_metrics)
        resource_free_stage_ids = job_state.get_stage_dependencies(stage_id)
        if job_state.is_root_stage(stage_id):
            resource_free_stage_ids.append(stage_id)
        rr_id = f"{job_id}:{stage_id}"
        update_stage_ecs_instances = self.ecs_manager.get_ecs_instances_by_rr(rr_id)
        update_stage_ecs_instance_ids = [instance.instance_id for instance in update_stage_ecs_instances]
        # TODO: Determine if resources can be reused by subsequent stages
        return JobStateUpdateResult(
            job_id=job_id,
            update_stage_ids=[stage_id],
            update_stage_ecs_instance_ids={stage_id: update_stage_ecs_instance_ids},
            resource_free_stage_ids=resource_free_stage_ids,
            exist_stage_op_update_reached_threshold=exist_stage_op_update_reached_threshold,
        )

    def update_job_state_resolved_stage(self, job_id: str, stage_id: int, stage_operators: StageOperators):
        job_state: ScheduleJobState = self.jobs_state[job_id]
        if job_state is None:
            raise ValueError(f"Job {job_id} not found.")
        job_state.update_stage_to_resolved(stage_id, stage_operators)
