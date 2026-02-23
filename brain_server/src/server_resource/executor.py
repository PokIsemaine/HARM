from abc import ABC
from typing import Optional

from server_resource.ecs_instance import ECSInstance
from server_resource.executor_state import ExecutorState


class Executor(ABC):
    """
    Abstract base class that defines the interface all executor types must implement.
    Executors are responsible for managing and tracking the lifecycle state of execution environments.
    """

    @property
    def state(self):
        """Get executor's current state"""
        return self._state

    @state.setter
    def state(self, state: ExecutorState):
        """Set executor state"""
        self._state = state

    @property
    def ecs_instance(self):
        return self._ecs_instance

    @ecs_instance.setter
    def ecs_instance(self, ecs_instance: ECSInstance):
        """Set executor's ECS instance"""
        self._ecs_instance = ecs_instance

    def to_failed(self, failed_reason: Optional[str] = None):
        raise NotImplementedError("Subclasses must implement this method.")

    def to_running(self, executor_id: Optional[str]):
        raise NotImplementedError("Subclasses must implement this method.")

    def to_stopping(self):
        raise NotImplementedError("Subclasses must implement this method.")

    def to_idle(self, executor_id: Optional[str]):
        raise NotImplementedError("Subclasses must implement this method.")


class StartingExecutor(Executor):
    def __init__(self, ecs_instance: ECSInstance):
        self.ecs_instance = ecs_instance
        self.state = ExecutorState.STARTING

    def to_running(self, executor_id: Optional[str]):
        return RunningExecutor(self.ecs_instance, executor_id)

    def to_idle(self, executor_id: Optional[str]):
        self.state = ExecutorState.IDLE
        return IdleExecutor(self.ecs_instance, executor_id)

    def to_failed(self, failed_reason: Optional[str] = None):
        """Set executor state to failed"""
        self.state = ExecutorState.FAILED
        return FailedExecutor(self.ecs_instance, failed_reason)

    def __repr__(self):
        return f"StartingExecutor(ecs_instance={self.ecs_instance})"


class FailedExecutor(Executor):
    def __init__(self, ecs_instance: ECSInstance, failed_reason: Optional[str] = None):
        self.ecs_instance = ecs_instance
        self.state = ExecutorState.FAILED
        self.failed_reason = failed_reason if failed_reason else "Unknown reason"

    def __repr__(self):
        return f"FailedExecutor(ecs_instance={self.ecs_instance}, failed_reason={self.failed_reason})"


class RunningExecutor(Executor):
    def __init__(self, ecs_instance: ECSInstance, executor_id):
        self.ecs_instance = ecs_instance
        self.state = ExecutorState.RUNNING
        self.executor_id = executor_id

    def to_stopping(self):
        self.state = ExecutorState.STOPPING

    def to_idle(self, executor_id: Optional[str]):
        if executor_id is not None:
            self.executor_id = executor_id
        return IdleExecutor(self.ecs_instance, self.executor_id)

    def __repr__(self):
        return f"RunningExecutor(ecs_instance={self.ecs_instance}, executor_id={self.executor_id})"


class IdleExecutor(Executor):
    def __init__(self, ecs_instance: ECSInstance, executor_id):
        self.ecs_instance = ecs_instance
        self.state = ExecutorState.IDLE
        self.executor_id = executor_id

    def __repr__(self):
        return f"IdleExecutor(ecs_instance={self.ecs_instance}, executor_id={self.executor_id})"

    def to_running(self, executor_id: Optional[str]):
        if executor_id is not None:
            self.executor_id = executor_id
        return RunningExecutor(self.ecs_instance, self.executor_id)
