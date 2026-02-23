from enum import IntFlag
import os
from typing import Optional

from loguru import logger

from aliyun_sdk_api.aliyun_client import AliyunClient
from common.bs_config import BSConfig
from common.event_waiter import EventWaiter
from resource_manager.ecs_tracker import ECSEventType, ECSInstanceTracker
from resource_manager.resource_request import ResourceRequest
from scheduler.common.stage_resource import StageResource
from server_resource.ecs_instance import ECSInstance, ECSInstanceState
import asyncio


class AllocResult:
    class ResultType(IntFlag):
        NoAlloc = 0
        AllocShared = 1
        AllocDedicated = 2
        AllocFailed = 3

    def __init__(
        self,
        result_type: ResultType = ResultType.NoAlloc,
        success: bool = False,
    ):
        self.result_type = result_type
        self.success = success
        self.alloc_instances = dict[str, ECSInstance]()  # instance_id -> ECSInstance

    def update_result_type(self, result_type: ResultType):
        # TODO: There might be issues here, should not simply use | to merge
        self.result_type |= result_type

    def add_alloc_instance(self, instance: ECSInstance):
        self.alloc_instances[instance.instance_id] = instance

    def set_success(self):
        self.success = True

    @staticmethod
    def merge(alloc_results: list["AllocResult"]) -> "AllocResult":
        """
        Merge multiple allocation results, return a new allocation result.
        """
        merged_result = AllocResult()
        for result in alloc_results:
            merged_result.result_type |= result.result_type
            merged_result.success = merged_result.success or result.success
            merged_result.alloc_instances.update(result.alloc_instances)
        return merged_result

    def __repr__(self):
        return f"AllocResult(result_type={self.result_type}, success={self.success}, alloc_instances={self.alloc_instances})"


class SharedResourcePool:
    def __init__(self, resource_pool_name: str, config: BSConfig):
        self.resource_pool_name = resource_pool_name
        self.config = config
        # ecs_instance_type -> ecs_instance_id -> ecs_instance
        self.notalloc = dict[str, dict[str, ECSInstance]]()
        self.alloc = dict[str, dict[str, ECSInstance]]()
        # ecs_instance_id -> ecs_instance_type
        self.index = dict[str, str]()
        self.prepared = not self.config.enable_shared_pool_prepare
        self.target_size: Optional[int] = None
        self.allow_free_instances = dict[str, ECSInstance]()
        self.scheduler_instance_id: Optional[str] = os.environ.get("SCHEDULER_INSTANCE_ID", None)

        self._shap_up_finish_event = asyncio.Event()
        self._unbind_event = asyncio.Event()
        self._target_size_up_event = asyncio.Event()

        # Event waiter
        self._event_waiter = EventWaiter(timeout=5.0)

    def has_enough_resource(self, resource: StageResource) -> bool:
        """
        Check if there are enough unallocated resources in the shared resource pool to satisfy the request.
        """
        ecs_instance_type = resource.vm_spec_name
        required_count = resource.vm_count
        available_count = len(self.notalloc.get(ecs_instance_type, {}))
        return available_count >= required_count

    def mostly_ecs_type(self) -> str:
        """
        Returns the ecs_instance_type with the most quantity in the current shared resource pool.
        """
        type_count = dict[str, int]()
        for ecs_instance_type, instances in self.notalloc.items():
            type_count[ecs_instance_type] = type_count.get(ecs_instance_type, 0) + len(instances)
        for ecs_instance_type, instances in self.alloc.items():
            type_count[ecs_instance_type] = type_count.get(ecs_instance_type, 0) + len(instances)

        if not type_count:
            return "ecs.c8i.large"  # default value

        mostly_type = max(type_count.items(), key=lambda x: x[1])[0]
        return mostly_type

    def notify_shap_up_finished(self):
        self._shap_up_finish_event.set()

    def get_shared_pool_size(self) -> int:
        return len(self.index)

    def get_notalloc_size(self) -> int:
        return sum(len(instances) for instances in self.notalloc.values())

    def get_allow_free_size(self) -> int:
        return len(self.allow_free_instances)

    def allow_free_all(self):
        for ecs_instance_id in list(self.index.keys()):
            self.allow_free(ecs_instance_id)

    def allow_free(self, ecs_instance_id: str) -> bool:
        # Transfer from notalloc to allow_free_instances
        ecs_instance_type = self.index.get(ecs_instance_id)
        if not ecs_instance_type:
            logger.error(
                f"SharedResourcePool: {self.resource_pool_name} cannot allow free for instance {ecs_instance_id}, not found in index"
            )
            return False
        if ecs_instance_id in self.allow_free_instances:
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is already allowed to be free"
            )
            return False

        if ecs_instance_id == self.scheduler_instance_id:
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is the scheduler instance, cannot allow free"
            )
            return False

        free_instance = self.notalloc.get(ecs_instance_type, {}).pop(ecs_instance_id, None)
        if not free_instance:
            free_instance = self.alloc.get(ecs_instance_type, {}).get(ecs_instance_id, None)
            if free_instance:
                logger.debug(
                    f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is allocated, cannot allow free, waiting unbind"
                )
            else:
                logger.error(
                    f"SharedResourcePool: {self.resource_pool_name} cannot allow free for instance {ecs_instance_id}, not found in notalloc or alloc"
                )
            return False

        self.allow_free_instances[ecs_instance_id] = free_instance
        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is now allowed to be free"
        )
        return True

    def disable_free(self, ecs_instance_id: str):
        # Transfer from allow_free_instances back to notalloc
        free_instance = self.allow_free_instances.pop(ecs_instance_id, None)
        if not free_instance:
            logger.error(
                f"SharedResourcePool: {self.resource_pool_name} cannot disable free for instance {ecs_instance_id}, not found in allow_free_instances"
            )
            return
        ecs_instance_type = self.index.get(ecs_instance_id)
        if not ecs_instance_type:
            logger.error(
                f"SharedResourcePool: {self.resource_pool_name} cannot disable free for instance {ecs_instance_id}, not found in index"
            )
            return
        self.notalloc.setdefault(ecs_instance_type, {})[ecs_instance_id] = free_instance
        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is no longer allowed to be free"
        )

    def describe_allocated_instances(self) -> str:
        allocated_instances_desc = []
        for ecs_instance_type, instances in self.alloc.items():
            for instance_id, ecs_instance in instances.items():
                bind_rr = ecs_instance.bind_rr_id if ecs_instance.bind_rr_id else "Unbound"
                allocated_instances_desc.append(f"{instance_id} (Type: {ecs_instance_type}, Bound to: {bind_rr})")
        return ", ".join(allocated_instances_desc)

    def describe_notallocated_instances(self) -> str:
        notallocated_instances_desc = []
        for ecs_instance_type, instances in self.notalloc.items():
            for instance_id, ecs_instance in instances.items():
                notallocated_instances_desc.append(f"{instance_id} (Type: {ecs_instance_type})")
        return ", ".join(notallocated_instances_desc)

    def describe_allow_free_instances(self) -> str:
        allow_free_instances_desc = []
        for instance_id, ecs_instance in self.allow_free_instances.items():
            allow_free_instances_desc.append(f"{instance_id} (Type: {ecs_instance.vm_spec_id})")
        return ", ".join(allow_free_instances_desc)

    def describe(self) -> str:
        return (
            f"SharedResourcePool: {self.resource_pool_name}, "
            f"Total Size: {self.get_shared_pool_size()}, "
            f"Allocated Size: {self.get_allocated_size()}, "
            f"Allocated Instances: {self.describe_allocated_instances()}, "
            f"Not Allocated Size: {self.get_notalloc_size()}, "
            f"Not Allocated Instances: {self.describe_notallocated_instances()}, "
            f"Allow Free Size: {self.get_allow_free_size()}, "
            f"Allow Free Instances: {self.describe_allow_free_instances()}"
        )

    def get_allocated_size(self) -> int:
        return sum(len(instances) for instances in self.alloc.values())

    def get_ecs_instance(self, ecs_instance_id: str) -> Optional[ECSInstance]:
        if ecs_instance_id not in self.index:
            return None
        vm_spec_id = self.index[ecs_instance_id]
        if ecs_instance_id in self.alloc.get(vm_spec_id, {}):
            return self.alloc[vm_spec_id][ecs_instance_id]
        if ecs_instance_id in self.notalloc.get(vm_spec_id, {}):
            return self.notalloc[vm_spec_id][ecs_instance_id]
        return None

    async def shap_up(self, target_size: int, aliyun_client: AliyunClient) -> list[str]:
        """
        Adjust the shared resource pool size to target_size, add instances to the pool.
        """
        added_cnt = target_size - self.get_shared_pool_size()
        if added_cnt <= 0:
            logger.debug(
                f"SharedResourcePool: {self.resource_pool_name} no need to shap up, "
                f"current size: {self.get_shared_pool_size()}, target size: {target_size}"
            )
            return []
        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} shap up from  {self.get_shared_pool_size()} to {target_size}"
        )
        self.target_size = target_size
        self._target_size_up_event.set()

        if not self.config.allow_vm_types or len(self.config.allow_vm_types) != 1:
            logger.warning("SharedResourcePool shap_up only support single vm type in allow_vm_types")
            return []

        ecs_instance_type = self.config.allow_vm_types[0]
        # Issue purchase request
        instance_ids = await aliyun_client.create_instance(
            ecs_instance_type,
            added_cnt,
            spot=True,
            mock=not self.config.enable_buy_instance,
            dry_run=not self.config.enable_buy_instance,
            instance_name="shared_pool_executor_shap_up",
        )
        await aliyun_client.await_instance_status_to_running_async(instance_ids)
        logger.debug(f"Instances {instance_ids} are now in Running state after creation")
        return instance_ids

    def shap_down(self, target_size: int, ecs_tracker: ECSInstanceTracker) -> tuple[int, list[ECSInstance]]:
        """
        Adjust the shared resource pool size to target_size, return current size and list of removed instances.
        Only remove unallocated instances. If there are not enough unallocated instances, return the minimum achievable size.
        """
        if target_size < 0:
            logger.error(f"SharedResourcePool: {self.resource_pool_name} invalid target size: {target_size}")
            return self.get_shared_pool_size(), []
        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} shap down from {self.get_shared_pool_size()} to {target_size}"
        )
        self.target_size = target_size

        current_size = self.get_shared_pool_size()

        remove_cnt = current_size - target_size

        if remove_cnt <= 0:
            logger.info(
                f"SharedResourcePool: {self.resource_pool_name} no need to shap, "
                f"current size: {current_size}, target size: {target_size}"
            )
            return current_size, []

        removed_instances = []
        actually_removed = 0

        # Only remove from allow_free_instances
        for ecs_instance_id in list(self.allow_free_instances.keys()):
            if remove_cnt <= 0:
                break
            ecs_instance = self.allow_free_instances.get(ecs_instance_id)
            if ecs_instance is None:
                logger.warning(
                    f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} not found when removing"
                )
                continue
            if ecs_instance.bind_rr_id is not None:
                logger.warning(
                    f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} "
                    f"is allocated when removing, skipping"
                )
                ecs_instance.unbind()

            removed_instances.append(ecs_instance)
            actually_removed += 1
            self.remove_ecs_instance(
                ecs_instance_id,
                ecs_tracker,
                reason=f"SharedPool shap from {current_size} to {target_size}, remove instance",
            )

            logger.debug(f"SharedResourcePool: {self.resource_pool_name} removed instance {ecs_instance_id} ")

        final_size = self.get_shared_pool_size()

        if final_size > target_size:
            allocated_count = sum(len(instances) for instances in self.alloc.values())
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} cannot reach target size {target_size}, "
                f"final size: {final_size} (allocated: {allocated_count}, "
                f"unallocated: {self.get_notalloc_size()}, "
                f"allow_free: {self.get_allow_free_size()})"
            )
        else:
            logger.info(
                f"SharedResourcePool: {self.resource_pool_name} shap completed, "
                f"removed {actually_removed} instances, final size: {final_size}"
            )

        return final_size, removed_instances

    async def prepare(self, aliyun_client: AliyunClient):
        if self.prepared or not self.config.enable_shared_pool_prepare:
            return
        # Get instance types and counts that need to be prepared from config
        prepare_resource = self.config.load_prepare_config()

        for ecs_instance_type, ecs_instances in self.notalloc.items():
            if ecs_instance_type in prepare_resource:
                prepare_resource[ecs_instance_type] = max(0, prepare_resource[ecs_instance_type] - len(ecs_instances))
                if prepare_resource[ecs_instance_type] == 0:
                    del prepare_resource[ecs_instance_type]
        if not prepare_resource:
            logger.info(f"SharedResourcePool: {self.resource_pool_name} no need to prepare more instances")
            self.prepared = True
            return

        async def create_and_collect(ecs_instance_type, count):
            instance_ids = await aliyun_client.create_instance(
                ecs_instance_type,
                count,
                spot=True,
                mock=not self.config.enable_buy_instance,
                dry_run=not self.config.enable_buy_instance,
                instance_name="shared_pool_executor",
            )
            return instance_ids

        tasks = [create_and_collect(ecs_instance_type, count) for ecs_instance_type, count in prepare_resource.items()]
        results = await asyncio.gather(*tasks)
        prepare_instance_ids = [instance_id for instance_ids in results for instance_id in instance_ids]

        # Wait for instances to start
        if prepare_instance_ids:
            await aliyun_client.await_instance_status_to_running_async(prepare_instance_ids)

        self.prepared = True
        logger.info(f"SharedResourcePool prepare instances: {prepare_instance_ids}")

    async def alloc_resource(self, rr: ResourceRequest, ecs_tracker: ECSInstanceTracker) -> AllocResult:
        logger.info(f"SharedResourcePool: {self.resource_pool_name} TRY to alloc resource for request {rr.request_id}")
        alloc_result = AllocResult()
        resource_type = rr.resource.ecs_instance_type
        if self.config.enable_scope_policy:
            log_prefix = f"SCOPE Policy [rr:{rr.request_id}]: "
        else:
            log_prefix = f"SharedResourcePool: {self.resource_pool_name} [rr:{rr.request_id}]: "
        while rr.resource.count > 0:
            if resource_type not in self.notalloc or not self.notalloc[resource_type]:
                if self.config.enable_scope_policy:
                    if self.allow_free_instances:
                        # Check if can reclaim some instances from allow_free_instances back to notalloc
                        free_instance_id = next(iter(self.allow_free_instances.keys()))
                        if not free_instance_id:
                            # Theoretically it was already judged that there are available resources before, so this situation of no free_instance_id should not occur
                            logger.warning(f"{log_prefix}No free instances available to reclaim")
                            continue
                        free_instance_type = self.index.get(free_instance_id)
                        if not free_instance_type or free_instance_type != resource_type:
                            # Under SCOPE policy, there is only one resource type, so type mismatch should not occur
                            logger.error(
                                f"{log_prefix}Free instance {free_instance_id} type mismatch, "
                                f"expected {resource_type}, got {free_instance_type}"
                            )
                            continue
                        self.disable_free(free_instance_id)
                        continue

                    if not self.target_size or self.target_size == 0:
                        logger.debug(
                            f"{log_prefix}Waiting for shared pool target size to be set for request {rr.request_id}"
                        )
                        await self._event_waiter.wait_single(self._target_size_up_event, "target_size_up", timeout=5.0)
                    else:
                        if self.target_size > self.get_shared_pool_size():
                            # Wait for shap_up to complete
                            logger.debug(f"{log_prefix}Waiting for shap_up to finish (target: {self.target_size})")
                            await self._event_waiter.wait_single(
                                self._shap_up_finish_event, "shap_up_finish", timeout=5.0
                            )
                        elif self.target_size == self.get_shared_pool_size():
                            # Wait for unbind or shap_up to complete
                            logger.debug(
                                f"{log_prefix}Reached target size {self.target_size}, waiting for unbind or shap_up"
                            )
                            triggered_event = await self._event_waiter.wait_any(
                                events=[(self._unbind_event, "unbind"), (self._shap_up_finish_event, "shap_up_finish")],
                                timeout=5.0,
                                log_prefix=log_prefix,
                            )
                            if triggered_event:
                                logger.debug(f"{log_prefix}Event '{triggered_event}' triggered, continuing")
                    continue
                else:
                    logger.debug(
                        f"SharedResourcePool: {self.resource_pool_name} no more available resources of type {resource_type} for request {rr.request_id}"
                    )
                    break

            if self.config.enable_scope_policy and self.target_size and self.get_allocated_size() >= self.target_size:
                # Wait for unbind or target_size increase
                logger.debug(
                    f"{log_prefix}Allocated size reached target {self.target_size}, "
                    f"waiting for unbind or target_size_up"
                )
                triggered_event = await self._event_waiter.wait_any(
                    events=[(self._unbind_event, "unbind"), (self._target_size_up_event, "target_size_up")],
                    timeout=5.0,
                    log_prefix=log_prefix,
                )
                if triggered_event:
                    logger.debug(f"{log_prefix}Event '{triggered_event}' triggered, continuing")
                continue

            ecs_instance_id, ecs_instance = self.notalloc[resource_type].popitem()
            if ecs_instance_id is None or ecs_instance is None:
                logger.debug(
                    f"SharedResourcePool: {self.resource_pool_name} no resource available for request {rr.request_id}"
                )
                break

            await ecs_instance.async_bind_request_id(rr.request_id)
            ecs_tracker.track_event(
                ECSEventType.SHARED_POOL_BIND,
                ecs_instance_id,
                job_id=rr.job_id,
                stage_id=rr.stage_id,
                instance_type=rr.resource.ecs_instance_type,
                details="AllocShared bind instance",
            )
            self.alloc.setdefault(resource_type, {})[ecs_instance_id] = ecs_instance
            logger.info(
                f"SharedResourcePool: {self.resource_pool_name} allocate resource {ecs_instance_id} for request {rr.request_id}"
            )
            alloc_result.add_alloc_instance(ecs_instance)
            rr.resource.count -= 1
            alloc_result.update_result_type(AllocResult.ResultType.AllocShared)

        if rr.resource.count == 0:
            alloc_result.set_success()
        return alloc_result

    def unbind_resource(self, ecs_instance_id: str, ecs_tracker: ECSInstanceTracker) -> bool:
        if ecs_instance_id not in self.index:
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} unbind resource {ecs_instance_id} failed, not found in index"
            )
            return False
        vm_spec_id = self.index[ecs_instance_id]

        # Check if instance is in alloc
        if vm_spec_id not in self.alloc or ecs_instance_id not in self.alloc[vm_spec_id]:
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} cannot unbind instance {ecs_instance_id}, "
                f"not found in allocated pool"
            )
            return False
        ecs_instance = self.alloc[vm_spec_id].pop(ecs_instance_id)
        # Verify instance status
        if ecs_instance.bind_rr_id is None:
            logger.warning(
                f"SharedResourcePool: {self.resource_pool_name} instance {ecs_instance_id} is not bound to any request"
            )

        # Unbind operation
        bound_rr_id = ecs_instance.bind_rr_id
        ecs_instance.unbind()

        # Move back to notalloc
        self.notalloc.setdefault(vm_spec_id, {})[ecs_instance_id] = ecs_instance

        # Record event
        ecs_tracker.track_event(
            ECSEventType.SHARED_POOL_UNBIND,
            ecs_instance_id,
            instance_type=vm_spec_id,
            details=f"UnbindShared unbind instance from request {bound_rr_id}",
        )

        # Trigger unbind event, notify waiting coroutines
        self._unbind_event.set()

        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} unbind resource {ecs_instance_id} "
            f"from request {bound_rr_id}, back to notalloc"
        )
        return True

    async def async_add_ecs_instance(
        self, ecs_instance: ECSInstance, ecs_tracker: ECSInstanceTracker, force_reset: bool = True
    ):
        if force_reset:
            await ecs_instance.async_force_reset_executor()
        self.add_ecs_instance(ecs_instance, ecs_tracker)

    def add_ecs_instance(self, ecs_instance: ECSInstance, ecs_tracker: ECSInstanceTracker):
        if ecs_instance.instance_id in self.index:
            logger.debug(
                f"SharedResourcePool: {self.resource_pool_name} ECS instance {ecs_instance.instance_id} already in pool"
            )
            return
        logger.info(
            f"SharedResourcePool: {self.resource_pool_name} add ECS instance {ecs_instance.instance_id} type {ecs_instance.vm_spec_id}"
        )
        self.index[ecs_instance.instance_id] = ecs_instance.vm_spec_id
        self.notalloc.setdefault(ecs_instance.vm_spec_id, {})[ecs_instance.instance_id] = ecs_instance
        ecs_tracker.track_event(
            ECSEventType.ADD_TO_SHARED,
            ecs_instance.instance_id,
            instance_type=ecs_instance.vm_spec_id,
            details="AddShared add instance to pool",
        )

    def remove_ecs_instance(
        self, ecs_instance_id: str, ecs_tracker: ECSInstanceTracker, reason: Optional[str] = None
    ) -> bool:
        if ecs_instance_id not in self.index:
            return False

        if ecs_instance_id not in self.allow_free_instances:
            logger.error(
                f"SharedResourcePool: {self.resource_pool_name} cannot remove instance {ecs_instance_id}, "
                f"not found in allow_free_instances"
            )
            return False
        del self.allow_free_instances[ecs_instance_id]
        del self.index[ecs_instance_id]
        if reason is None:
            reason = "RemoveShared remove instance from pool"
        ecs_tracker.track_event(ECSEventType.REMOVE_FROM_SHARED, ecs_instance_id, details=reason)
        return True

    def in_pool(self, ecs_instance_id: str) -> bool:
        return ecs_instance_id in self.index


class DedicatedResourcePool:
    def __init__(self, config: BSConfig):
        # request_id -> instance_id -> ecs_instance
        self.ecs_instances = dict[str, dict[str, ECSInstance]]()
        self.ecs_instance_id_to_rr = dict[str, ResourceRequest]()
        self.config = config

    def in_pool(self, ecs_instance_id: str) -> bool:
        return ecs_instance_id in self.ecs_instance_id_to_rr

    async def try_alloc_resource(
        self, rr: ResourceRequest, aliyun_client: AliyunClient, ecs_tracker: ECSInstanceTracker
    ) -> AllocResult:
        """
        After ECS Running, bind_request_id. If all succeed, return True.
        """
        alloc_result = AllocResult()
        logger.info(f"ECSManager try_alloc_dedicated_resource: {rr.request_id} realloc: {rr.realloc}")

        if rr.request_id in self.ecs_instances and not rr.realloc:
            instance_ids = list(self.ecs_instances[rr.request_id].keys())
            instance_status_list = await aliyun_client.describe_instance_status_async(instance_ids)
            running_instance_ids = [
                instance_status.instance_id
                for instance_status in instance_status_list
                if instance_status.status == "Running"
            ]
            stop_instance_ids = [
                instance_status.instance_id
                for instance_status in instance_status_list
                if instance_status.status in ["Stopped", "Stopping"]
            ]
            waiting_instance_ids = [
                instance_status.instance_id
                for instance_status in instance_status_list
                if instance_status.status in ["Starting", "Pending"]
            ]

            if stop_instance_ids:
                raise NotImplementedError(
                    f"Instance {stop_instance_ids} is stopped or stopping, cannot allocate resource. need to restart it."
                )
            if waiting_instance_ids:
                logger.debug(f"Waiting for instances {waiting_instance_ids} to be in Running state")
                await aliyun_client.await_instance_status_to_running_async(waiting_instance_ids)
                logger.debug(f"Instances {waiting_instance_ids} are now in Running state")
                running_instance_ids.extend(waiting_instance_ids)

            for instance_id in running_instance_ids:
                if rr.resource.count <= 0:
                    break
                ecs_instance = self.ecs_instances[rr.request_id][instance_id]
                if ecs_instance.state == ECSInstanceState.Allocated:
                    logger.warning(
                        f"Instance {instance_id} is already allocated, skipping allocation for request {rr.request_id}"
                    )
                    continue
                await self.ecs_instances[rr.request_id][instance_id].async_bind_request_id(rr.request_id)
                self.ecs_instance_id_to_rr[instance_id] = rr
                alloc_result.add_alloc_instance(ecs_instance)
                ecs_tracker.track_event(
                    ECSEventType.DEDICATED_POOL_BIND,
                    instance_id,
                    job_id=rr.job_id,
                    stage_id=rr.stage_id,
                    instance_type=rr.resource.ecs_instance_type,
                    details="AllocDedicated bind owned instance",
                )
                rr.resource.count -= 1
                alloc_result.update_result_type(AllocResult.ResultType.AllocDedicated)

        # Buy now
        if rr.resource.count > 0:
            # If there are still unallocated resources, it means resources have not been fully allocated yet
            logger.info(
                f"Not all resources allocated for request {rr.request_id}, remaining count: {rr.resource.count}"
            )

            logger.info(
                f"Allocating dedicated resources for request {rr.request_id}, real buy: {self.config.enable_buy_instance}"
            )
            # Issue purchase request
            instance_ids = await aliyun_client.create_instance(
                rr.resource.ecs_instance_type,
                rr.resource.count,
                spot=True,
                mock=not self.config.enable_buy_instance,
                dry_run=not self.config.enable_buy_instance,
                instance_name=f"executor_{rr.request_id}_dedicated",
            )
            # Wait for purchased instances to finish starting
            logger.debug(
                f"rr:{rr.request_id}, Waiting for instances {instance_ids} to be in Running state after creation"
            )
            await aliyun_client.await_instance_status_to_running_async(instance_ids)

            logger.debug(f"Instances {instance_ids} are now in Running state after creation")
            ecs_instances = await aliyun_client.async_describe_instances(instance_ids=instance_ids)
            for instance_id, ecs_instance in ecs_instances.items():
                ecs_tracker.track_event(
                    ECSEventType.LAUNCH_SUCCESS,
                    instance_id,
                    job_id=rr.job_id,
                    stage_id=rr.stage_id,
                    instance_type=rr.resource.ecs_instance_type,
                    details="AllocDedicated launch new instance",
                )
                self.ecs_instances.setdefault(rr.request_id, {})[instance_id] = ecs_instance
                ecs_tracker.track_event(
                    ECSEventType.ADD_TO_DEDICATED,
                    instance_id,
                    job_id=rr.job_id,
                    stage_id=rr.stage_id,
                    instance_type=rr.resource.ecs_instance_type,
                    details="AllocDedicated add new instance to pool",
                )
                logger.info(
                    f"Allocated new ECS instance {instance_id} for request {rr.request_id}, type: {ecs_instance.vm_spec_id}"
                )

                await self.ecs_instances[rr.request_id][instance_id].async_bind_request_id(rr.request_id)
                self.ecs_instance_id_to_rr[instance_id] = rr
                alloc_result.add_alloc_instance(ecs_instance)
                ecs_tracker.track_event(
                    ECSEventType.DEDICATED_POOL_BIND,
                    instance_id,
                    job_id=rr.job_id,
                    stage_id=rr.stage_id,
                    instance_type=rr.resource.ecs_instance_type,
                    details="AllocDedicated bind new instance",
                )
                rr.resource.count -= 1
                alloc_result.update_result_type(AllocResult.ResultType.AllocDedicated)

        if rr.resource.count == 0:
            alloc_result.set_success()

        return alloc_result

    def unbind_resource(self, ecs_instance_id: str, ecs_tracker: ECSInstanceTracker) -> bool:
        if ecs_instance_id not in self.ecs_instance_id_to_rr:
            logger.warning(
                f"ECS instance {ecs_instance_id} not found in dedicated pool ecs_instance_id_to_rr, cannot unbind."
            )
            return False
        rr = self.ecs_instance_id_to_rr[ecs_instance_id]
        ecs_instance = self.ecs_instances[rr.request_id][ecs_instance_id]
        if ecs_instance is None or ecs_instance.bind_rr_id is None:
            logger.warning(f"ECS instance {ecs_instance_id} is not bound to any request, cannot unbind.")
            return False
        ecs_instance.unbind()
        ecs_tracker.track_event(
            ECSEventType.DEDICATED_POOL_UNBIND,
            ecs_instance_id,
            job_id=rr.job_id,
            stage_id=rr.stage_id,
            instance_type=rr.resource.ecs_instance_type,
            details="UnbindDedicated unbind instance",
        )
        return True

    def remove_ecs_instance(self, ecs_instance_id: str, ecs_tracker: ECSInstanceTracker) -> bool:
        if ecs_instance_id not in self.ecs_instance_id_to_rr:
            return False
        rr = self.ecs_instance_id_to_rr[ecs_instance_id]
        if rr.request_id not in self.ecs_instances:
            return False
        if ecs_instance_id not in self.ecs_instances[rr.request_id]:
            return False
        del self.ecs_instances[rr.request_id][ecs_instance_id]
        del self.ecs_instance_id_to_rr[ecs_instance_id]
        ecs_tracker.track_event(
            ECSEventType.REMOVE_FROM_DEDICATED, ecs_instance_id, details="RemoveDedicated remove instance from pool"
        )
        return True

    def get_ecs_instance(self, ecs_instance_id: str) -> Optional[ECSInstance]:
        if ecs_instance_id not in self.ecs_instance_id_to_rr:
            return None
        rr = self.ecs_instance_id_to_rr[ecs_instance_id]
        if rr.request_id not in self.ecs_instances:
            return None
        if ecs_instance_id not in self.ecs_instances[rr.request_id]:
            return None
        return self.ecs_instances[rr.request_id][ecs_instance_id]
