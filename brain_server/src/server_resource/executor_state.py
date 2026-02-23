import enum


class ExecutorState(enum.Enum):
    # Executor has started and is assigned a task
    RUNNING = "running"
    STOPPED = "stopped"
    FAILED = "failed"
    STARTING = "starting"
    STOPPING = "stopping"
    # Executor has started but is not assigned a task
    IDLE = "idle"
