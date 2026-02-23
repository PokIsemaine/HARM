from collections import deque
import enum
from typing import Optional
from dataclasses import dataclass

from server_resource.ecs_instance import ECSInstance


class ResourceMonitorRequestStatus(enum.Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ResourceMonitorRequest:
    """Resource monitoring collection request"""

    job_id: str
    stage_id: int
    job_name: str
    monitor_ecs_instance: list[ECSInstance]
    retry_count: int = 0
    max_retries: int = 3
    status: ResourceMonitorRequestStatus = ResourceMonitorRequestStatus.PENDING

    @property
    def request_id(self) -> str:
        return f"{self.job_id}:{self.stage_id}"


class ResourceMonitorRequestQueue:
    """Resource monitoring request queue"""

    def __init__(self):
        self._queue = deque[ResourceMonitorRequest]()
        self._pending = set()  # Set of pending request IDs
        self._processing = set()  # Set of request IDs being processed

    def add_request(self, request: ResourceMonitorRequest):
        """Add resource monitoring request"""
        request_id = request.request_id

        # Check if the same request is already in the queue or being processed
        if request_id in self._processing:
            return False

        # Check if the same request already exists in the queue
        for existing_request in self._queue:
            if existing_request.request_id == request_id:
                return False

        self._queue.append(request)
        self._pending.add(request.request_id)
        return True

    def process_request(self) -> Optional[ResourceMonitorRequest]:
        """Get the next pending request"""
        if not self._queue:
            return None

        request = self._queue.popleft()
        self._pending.discard(request.request_id)
        self._processing.add(request.request_id)
        request.status = ResourceMonitorRequestStatus.IN_PROGRESS
        return request

    def is_processing(self, request_id: str) -> bool:
        """Check if the request is being processed"""
        return request_id in self._processing

    def is_pending(self, request_id: str) -> bool:
        return request_id in self._pending

    def complete_request(self, request_id: str):
        """Mark request as completed"""
        self._processing.discard(request_id)

    def retry_request(self, request: ResourceMonitorRequest):
        """Retry request"""
        request.retry_count += 1
        request.status = ResourceMonitorRequestStatus.PENDING
        self._processing.discard(request.request_id)

        if request.retry_count <= request.max_retries:
            self._queue.append(request)
            return True
        else:
            # Exceeded retry count, mark as failed
            request.status = ResourceMonitorRequestStatus.FAILED
            return False

    def is_empty(self) -> bool:
        """Check if queue is empty"""
        return len(self._queue) == 0

    def size(self) -> int:
        """Get queue size"""
        return len(self._queue)
