import csv
from dataclasses import dataclass
import os
import time
from typing import Optional
from loguru import logger
from resource_manager.ecs_manager import ECSManager
from server_resource.executor import Executor, IdleExecutor, ExecutorState


class ExecutorManager:
    def __init__(self, ecs_manager: ECSManager):
        # instance_id -> Executor
        self.executors: dict[str, Executor] = {}
        self.register_notify_file = "/tmp/register_notify.csv"
        self._init_notify_files()
        self.ecs_manager = ecs_manager

    def _init_notify_files(self):
        """Initialize notification files"""
        if not os.path.exists(self.register_notify_file):
            with open(self.register_notify_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "instance_id", "executor_id"])

    def _write_register_notify(self, instance_id: str, executor_id: str):
        """Append executor registration information to CSV file"""
        try:
            current_timestamp = int(time.time())
            with open(self.register_notify_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([current_timestamp, instance_id, executor_id])

            logger.info(f"Recorded register notify: instance={instance_id}, executor={executor_id}")
        except Exception as e:
            logger.error(f"Failed to write register notify: {e}")

    def register_executor(self, ecs_instance_id: str, executor_id) -> bool:
        logger.info(f"Registering executor, ecs_instance_id: {ecs_instance_id}, executor_id: {executor_id}")
        # If it's a new executor, register directly
        scheduler_instance_id = os.environ.get("SCHEDULER_INSTANCE_ID", None)
        if scheduler_instance_id is None:
            raise ValueError("SCHEDULER_INSTANCE_ID environment variable is not set")
        if ecs_instance_id == scheduler_instance_id:
            logger.warning(f"ECS instance {ecs_instance_id} is the scheduler instance, skipping registration")
            return True
        ecs_instance = self.ecs_manager.get_ecs_instance(ecs_instance_id)
        if ecs_instance is None:
            logger.error(f"ECS instance {ecs_instance_id} not found in ECS manager")
            return False

        if ecs_instance_id not in self.executors:
            self.executors[ecs_instance_id] = IdleExecutor(ecs_instance, executor_id)
            ecs_instance.update_executor_idle()
            logger.info(f"Executor {ecs_instance_id} registered successfully as new executor")
            self._write_register_notify(ecs_instance_id, executor_id)
            return True

        ecs_instance.update_executor_idle()

        executor = self.executors[ecs_instance_id]
        # Handle based on executor's current state
        if executor.state == ExecutorState.STARTING:
            self.executors[ecs_instance_id] = executor.to_idle(executor_id)
            ecs_instance.update_executor_idle()
            logger.info(f"Executor on ECS {ecs_instance_id} registered successfully from STARTING state")
            self._write_register_notify(ecs_instance_id, executor_id)
            return True
        elif executor.state == ExecutorState.IDLE:
            logger.debug(f"Executor on ECS {ecs_instance_id} is already registered and idle")
            return True
        elif executor.state == ExecutorState.RUNNING:
            executor_id_value = getattr(executor, "executor_id", None)
            logger.warning(
                f"Executor on ECS {ecs_instance_id} is already registered and running with executor_id {executor_id_value}"
            )
            return False
        else:
            logger.error(f"Executor on ECS {ecs_instance_id} is in an invalid state: {executor.state}")
            return False

    def unbind_stage_executors(self, job_id: str, stage_id: str) -> None:
        ecs_instances = self.ecs_manager.get_ecs_instances_by_rr(f"{job_id}:{stage_id}")
        for ecs_instance in ecs_instances:
            ecs_instance_id = ecs_instance.instance_id
            executor = self.executors.get(ecs_instance_id, None)
            if executor and executor.state == ExecutorState.RUNNING:
                self.executors[ecs_instance_id] = executor.to_idle(None)
                logger.info(f"Unbound executor for ecs_instance_id: {ecs_instance_id}")
            else:
                logger.warning(f"No running executor found for ecs_instance_id: {ecs_instance_id} to unbind")

    @dataclass
    class MatchResult:
        def __init__(self, executor_id: str, ecs_instance_id: str, ecs_instance_type: str):
            self.executor_id = executor_id
            self.ecs_instance_id = ecs_instance_id
            self.ecs_instance_type = ecs_instance_type

    def match_executor(self, job_id, stage_id, task_idx: int) -> Optional[MatchResult]:
        request_id = f"{job_id}:{stage_id}"
        if request_id not in self.ecs_manager.rr_instances:
            logger.debug(f"{request_id} not found in rr_instances, waiting...")
            return None
        if not self.ecs_manager.rr_instances[request_id]:
            logger.warning(f"{request_id} has no associated ECS instances, waiting...")
            return None
        ecs_instances = self.ecs_manager.rr_instances[request_id]

        ecs_instance_id = ecs_instances[task_idx % len(ecs_instances)]
        ecs_instance = self.ecs_manager.get_ecs_instance(ecs_instance_id)
        if ecs_instance is None:
            logger.warning(f"request_id: {request_id}, ecs_instance_id: {ecs_instance_id} not found")
            return None
        executor = self.executors.get(ecs_instance_id)
        if executor is None:
            logger.warning(f"Executor for ecs_instance_id: {ecs_instance_id} not found")
            return None
        if executor.state == ExecutorState.IDLE:
            self.executors[ecs_instance_id] = executor.to_running(None)
            ecs_instance.update_executor_running()
        elif executor.state == ExecutorState.RUNNING and ecs_instance.bind_rr_id == request_id:
            logger.debug(f"Reusing running executor for ecs_instance_id: {ecs_instance_id}")
        else:
            logger.warning(
                f"Executor for ecs_instance_id: {ecs_instance_id} is not idle. Current state: {executor.state}"
            )
            return None

        self.ecs_manager.instance_scheduled(job_id, stage_id, ecs_instance_id)
        if executor.executor_id is None:
            return None
        return self.MatchResult(
            executor_id=executor.executor_id,
            ecs_instance_id=ecs_instance_id,
            ecs_instance_type=ecs_instance.vm_spec_id,
        )
