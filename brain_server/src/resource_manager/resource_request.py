import copy
from dataclasses import dataclass
import queue
import threading
import time
from typing import Optional
from loguru import logger
from heapdict import heapdict

from common.bs_config import BSConfig
from scheduler.common.job_state import ScheduleJobState


class ResourceRequest:
    """
    Represents a resource request for a specific job stage in the ECS resource manager.

    Attributes:
        job_id (str): Identifier for the job associated with this request.
        stage_id (int): Identifier for the stage within the job.
        pred_start_timestamp (float): Timestamp when the resource is predicted to start.
        resource (ResourceRequest.Resource): Resource specification for the request.
        request_timestamp (float): Timestamp when the request was created.

    Classes:
        Resource: Data class representing the resource specification, including count and ECS instance type.

    Methods:
        update_request(pred_start_timestamp, resource):
            Updates the pred_start_timestamp and resource specification for the request.

        request_id (property):
            Returns a unique identifier for the request, combining job_id and stage_id.
    """

    @dataclass
    class Resource:
        count: int
        ecs_instance_type: str

        def __repr__(self):
            return f"Resource(count={self.count}, ecs_instance_type={self.ecs_instance_type})"

    def __init__(
        self, job_id: str, stage_id: int, pred_start_time: int, request_timestamp, resource: Resource, realloc: bool
    ):
        # Need to track job_id and stage_id, used later to update priority and requested resource specification
        self.job_id: str = job_id
        self.stage_id: int = stage_id

        self.resource = resource
        self.request_timestamp = request_timestamp  # Request timestamp
        self.pred_start_time = pred_start_time  # Predicted start time, time difference from request_timestamp in ms
        self.realloc = realloc

    def update_request(self, pred_start_time: int, resource: Optional[Resource]):
        self.pred_start_time = pred_start_time
        if resource:
            self.resource = resource
        logger.info(
            f"ResourceRequest {self.request_id} updated to pred_start_time {self.pred_start_time} pred_start_timestamp {self.pred_start_timestamp},  resource {self.resource}"
        )

    @property
    def pred_start_timestamp(self) -> int:
        """Predicted absolute start timestamp (in seconds)."""
        return self.request_timestamp + self.pred_start_time / 1000

    @property
    def request_id(self) -> str:
        """Unique identifier combining job_id and stage_id."""
        return f"{self.job_id}:{self.stage_id}"

    def __repr__(self):
        return f"ResourceRequest(job_id={self.job_id}, stage_id={self.stage_id}, pred_start_time={self.pred_start_time}, request_timestamp={self.request_timestamp}, resource={self.resource}, realloc={self.realloc})"


class UpdateResourceRequestResult:
    def __init__(
        self, success: bool, pred_start_time: int, pred_start_timestamp: int, vm_spec_name: str, vm_count: int
    ):
        self.success = success
        self.pred_start_time = pred_start_time
        self.pred_start_timestamp = pred_start_timestamp
        self.vm_spec_name = vm_spec_name
        self.vm_count = vm_count

    def __repr__(self):
        return f"UpdateResourceRequestResult(success={self.success}, pred_start_time={self.pred_start_time}, pred_start_timestamp={self.pred_start_timestamp}, vm_spec_name={self.vm_spec_name}, vm_count={self.vm_count})"


class ResourceRequestPQ:
    def __init__(self, config: BSConfig):
        self.config = config
        self._lock = threading.Lock()
        # key: request_id, value: pred_start_timestamp
        # pred_start_timestamp as the priority
        self.rr_pq = heapdict()
        self.rr_dict = dict[str, ResourceRequest]()
        self.rr_job_map = dict[str, set[str]]()  # job_id -> set of request_ids
        self.rr_process_timestamp = dict[str, int]()
        self.rr_processing = dict[str, ResourceRequest]()  # request_id -> ResourceRequest

    def peek_rr(self):
        """Returns the item with highest priority (ResourceRequest, pred_start_timestamp), without dequeueing."""
        with self._lock:
            if not self.rr_pq:
                return None, None
            request_id, pred_start_timestamp = self.rr_pq.peekitem()
            peak_rr = self.rr_dict[request_id]
            return peak_rr, pred_start_timestamp

    def pop_rr(self):
        """Pops and returns the most urgent request (ResourceRequest, pred_start_timestamp)."""
        with self._lock:
            if not self.rr_pq:
                return None, None
            request_id, pred_start_timestamp = self.rr_pq.popitem()
            rr = self.rr_dict.pop(request_id, None)
            # Record processing timestamp in ms
            self.rr_process_timestamp[request_id] = int(time.time())
            self.rr_processing[request_id] = copy.deepcopy(rr)
            return rr, pred_start_timestamp

    def need_update(self, old_job_state: ScheduleJobState, new_job_state: ScheduleJobState) -> bool:
        job_id = old_job_state.job_id
        if job_id not in self.rr_job_map:
            logger.warning(f"ResourceRequestPQ: {job_id} not found in rr_job_map, cannot trade_off_check")
            return False

        old_job_latency = old_job_state.estimate_job_latency()
        new_job_latency = new_job_state.estimate_job_latency()
        old_job_cost = old_job_state.estimate_job_cost()
        new_job_cost = new_job_state.estimate_job_cost()

        return new_job_latency < old_job_latency and old_job_cost >= new_job_cost

    def update_rr(
        self, job_id: str, stage_id: int, pred_start_time: int, resource: Optional[ResourceRequest.Resource]
    ) -> UpdateResourceRequestResult:
        """
        If a request for (job_id, stage_id) exists, update its pred_start_time and resource and return True,
        otherwise return False.
        """
        request_id = f"{job_id}:{stage_id}"
        with self._lock:
            if request_id not in self.rr_pq or request_id not in self.rr_dict:
                rr_process_timestamp = self.rr_process_timestamp.get(request_id)
                # Request has already started being processed
                if not rr_process_timestamp:
                    raise ValueError(f"ResourceRequestPQ: {request_id} not found, cannot update_rr")

                if request_id in self.rr_processing:
                    self.rr_processing[request_id].update_request(pred_start_time, resource)
                    processing_rr = self.rr_processing[request_id]
                    if not resource:  # Only update predicted start time, still use previous resource
                        logger.debug(
                            f"ResourceRequestPQ: {request_id} has been proccessed(ing), needn't update pred_start_timestamp"
                        )
                        return UpdateResourceRequestResult(
                            success=False,
                            pred_start_time=pred_start_time,
                            pred_start_timestamp=processing_rr.pred_start_timestamp,
                            vm_spec_name=processing_rr.resource.ecs_instance_type,
                            vm_count=processing_rr.resource.count,
                        )

                    # Need to update both resource and predicted start time
                    # TODO: Replace originally requested resource
                    logger.warning("not support change resource now, because the resource has been allocated")
                    return UpdateResourceRequestResult(
                        success=False,
                        pred_start_time=pred_start_time,
                        pred_start_timestamp=processing_rr.pred_start_timestamp,
                        vm_spec_name=processing_rr.resource.ecs_instance_type,
                        vm_count=processing_rr.resource.count,
                    )
                raise ValueError(f"ResourceRequestPQ: {request_id} not found, cannot update_rr")

            self.rr_dict[request_id].update_request(pred_start_time, resource)
            self.rr_pq[request_id] = self.rr_dict[request_id].pred_start_timestamp
            return UpdateResourceRequestResult(
                success=True,
                pred_start_time=pred_start_time,
                pred_start_timestamp=self.rr_dict[request_id].pred_start_timestamp,
                vm_spec_name=self.rr_dict[request_id].resource.ecs_instance_type,
                vm_count=self.rr_dict[request_id].resource.count,
            )

    def realloc_rr(self, request_id: str) -> Optional[ResourceRequest]:
        """
        Mark a request for resource reallocation.
        """
        with self._lock:
            self.rr_process_timestamp.pop(request_id, None)
            rr = self.rr_processing.pop(request_id, None)
            if not rr:
                logger.warning(f"ResourceRequestPQ: {request_id} not found in processing, cannot realloc_rr")
                return None
            rr.realloc = True
            return self._readd_rr(rr)

    def add_rr(self, job_id, stage_id, pred_start_time: int, request_timestamp, resource, realloc: bool) -> bool:
        """
        Add a new request.
        """
        request_id = f"{job_id}:{stage_id}"
        with self._lock:
            if request_id in self.rr_pq:
                logger.warning(f"ResourceRequestPQ: {request_id} already exists, skipping add_rr")
                return False
            rr = ResourceRequest(job_id, stage_id, pred_start_time, request_timestamp, resource, realloc)
            self.rr_pq[request_id] = rr.pred_start_timestamp
            self.rr_dict[request_id] = rr
            self.rr_job_map.setdefault(job_id, set()).add(request_id)
            return True

    def _readd_rr(self, rr: ResourceRequest) -> Optional[ResourceRequest]:
        request_id = rr.request_id
        if request_id in self.rr_pq:
            logger.warning(f"ResourceRequestPQ: {request_id} already exists, skipping readd_rr")
            return None
        self.rr_pq[request_id] = rr.pred_start_timestamp
        self.rr_dict[request_id] = rr
        return copy.deepcopy(rr)

    def readd_rr(self, rr: ResourceRequest) -> Optional[ResourceRequest]:
        """
        Re-add a request to the queue.
        """
        with self._lock:
            return self._readd_rr(rr)


class FreeStageResourceRequest:
    def __init__(self, job_id: str, stage_id: int, free_instance_ids: list[str]):
        self.job_id = job_id
        self.stage_id = stage_id
        self.free_instance_ids = free_instance_ids

    @property
    def request_id(self) -> str:
        """Unique identifier combining job_id and stage_id."""
        return f"{self.job_id}:{self.stage_id}"

    def __repr__(self):
        return f"FreeStageResourceRequest(job_id={self.job_id}, stage_id={self.stage_id}, free_instance_ids={self.free_instance_ids})"


class FreeStageResourceRequestQueue:
    def __init__(self):
        self._lock = threading.Lock()
        self._queue: queue.Queue[FreeStageResourceRequest] = queue.Queue()

    def add_request(self, fs_rr: FreeStageResourceRequest):
        with self._lock:
            self._queue.put(fs_rr)

    def get_request(self) -> Optional[FreeStageResourceRequest]:
        with self._lock:
            if self._queue.empty():
                return None
            return self._queue.get()
