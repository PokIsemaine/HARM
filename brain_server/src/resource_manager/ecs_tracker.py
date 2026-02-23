import time
from enum import Enum
from typing import Optional


from common.bs_config import BSConfig


class ECSEventType(Enum):
    """ECS instance lifecycle event types"""

    LAUNCH_SUCCESS = "launch_success"  # ECS instance launch successful
    SHARED_POOL_BIND = "shared_pool_bind"  # ECS instance bound to shared pool
    SHARED_POOL_UNBIND = "shared_pool_unbind"  # ECS instance unbound from shared pool
    DEDICATED_POOL_BIND = "dedicated_pool_bind"  # ECS instance bound to dedicated pool (On-demand Pool)
    DEDICATED_POOL_UNBIND = "dedicated_pool_unbind"  # ECS instance unbound from dedicated pool
    ADD_TO_SHARED = "add_to_shared"  # Add to shared pool
    REMOVE_FROM_SHARED = "remove_from_shared"  # Remove from shared pool
    ADD_TO_DEDICATED = "add_to_dedicated"  # Add to dedicated pool
    REMOVE_FROM_DEDICATED = "remove_from_dedicated"  # Remove from dedicated pool
    FREE_REQUESTED = "free_requested"  # Release requested
    FREE_SUCCESS = "free_success"  # Release successful
    SCHEDULED = "scheduled"  # Instance scheduled
    SCHEDULED_REQUESTED = "scheduled_requested"  # Instance scheduling requested

    ADD_PREDICT_STAGE_START_TIME = "add_predict_stage_start_time"  # Add predicted stage start time
    UPDATE_PREDICT_STAGE_START_TIME = "update_predict_stage_start_time"  # Update predicted stage start time

    REALLOC_RESOURCE = "realloc_resource"  # Reallocate resource request
    SHARED_POOL_PREPARE_FINISHED = "shared_pool_prepare_finished"  # Shared pool preparation finished


class ECSEvent:
    """ECS event record"""

    def __init__(
        self,
        event_id: int,
        event_type: ECSEventType,
        instance_id: Optional[str] = None,
        job_id: Optional[str] = None,
        stage_id: Optional[int] = None,
        instance_type: Optional[str] = None,
        pred_start_timestamp: Optional[int] = None,
        successful: Optional[bool] = None,
        details: Optional[str] = None,
    ):
        self.event_id = event_id
        self.instance_id = instance_id
        self.event_type = event_type
        self.timestamp = time.time()  # Record the timestamp when the event occurred (in seconds, not ms)
        self.job_id = job_id
        self.stage_id = stage_id
        self.instance_type = instance_type
        self.pred_start_timestamp = pred_start_timestamp
        self.successful = successful
        self.details = details or ""


class ECSInstanceTracker:
    """ECS instance tracker"""

    def __init__(self, config: BSConfig):
        self.config = config
        self.ecs_tracker_dir = config.run_data_dir / "ecs_tracker"
        self.ecs_tracker_dir.mkdir(parents=True, exist_ok=True)
        self.ecs_tracker_file = self.ecs_tracker_dir / f"ecs_events_{int(time.time())}.jsonl"
        self.event_counter = 0

    def track_event(
        self,
        event_type: ECSEventType,
        instance_id: Optional[str],
        job_id: Optional[str] = None,
        stage_id: Optional[int] = None,
        instance_type: Optional[str] = None,
        # Event: ADD/UPDATE_PREDICT_STAGE_START_TIME
        pred_start_timestamp: Optional[int] = None,
        successful: Optional[bool] = None,
        # Other details
        details: Optional[str] = None,
    ):
        event = ECSEvent(
            self.event_counter,
            event_type,
            instance_id,
            job_id,
            stage_id,
            instance_type,
            pred_start_timestamp,
            successful,
            details,
        )
        with self.ecs_tracker_file.open("a") as f:
            import json

            f.write(
                json.dumps(
                    {
                        "event_id": self.event_counter,
                        "timestamp": event.timestamp,
                        "instance_id": event.instance_id,
                        "event_type": event.event_type.value,
                        "job_id": event.job_id,
                        "stage_id": event.stage_id,
                        "instance_type": event.instance_type,
                        "pred_start_timestamp": pred_start_timestamp,
                        "successful": successful,
                        "details": event.details,
                    }
                )
                + "\n"
            )
        self.event_counter += 1
