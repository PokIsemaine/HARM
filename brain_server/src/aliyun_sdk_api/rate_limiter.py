import asyncio
from dataclasses import dataclass, field
import random
import time


@dataclass
class APIRateLimiter:
    """API rate limiter controller"""

    last_call_time: float = 0.0
    min_interval: float = 1.5  # Base minimum interval
    throttle_count: int = 0  # Consecutive throttling count
    success_count: int = 0  # Consecutive success count
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def acquire(self) -> None:
        """Acquire API call permission"""
        async with self.lock:
            current_time = time.time()
            time_since_last_call = current_time - self.last_call_time

            # Dynamically calculate wait interval
            if self.throttle_count > 0:
                # Increase interval after being throttled
                adaptive_interval = self.min_interval * (2.0 ** min(self.throttle_count, 4))
            elif self.success_count > 5:
                # After consecutive successes, interval can be slightly reduced
                adaptive_interval = self.min_interval * 0.8
            else:
                adaptive_interval = self.min_interval

            # Add random jitter
            jitter = random.uniform(0, adaptive_interval * 0.2)
            total_interval = adaptive_interval + jitter

            if time_since_last_call < total_interval:
                sleep_time = total_interval - time_since_last_call
                await asyncio.sleep(sleep_time)

            self.last_call_time = time.time()

    def record_success(self) -> None:
        """Record successful call"""
        self.success_count += 1
        self.throttle_count = 0

    def record_throttle(self) -> None:
        """Record throttling"""
        self.throttle_count += 1
        self.success_count = 0


class GlobalAPIRateManager:
    """Global API rate limit manager (singleton pattern)"""

    _instance = None
    _lock = asyncio.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "limiters"):
            self.limiters: dict[str, APIRateLimiter] = {}

    def get_limiter(self, api_name: str, min_interval: float = 1.5) -> APIRateLimiter:
        """Get rate limiter for specified API"""
        if api_name not in self.limiters:
            self.limiters[api_name] = APIRateLimiter(min_interval=min_interval)
        return self.limiters[api_name]
