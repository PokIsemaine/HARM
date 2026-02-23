import asyncio
from typing import Optional
from loguru import logger


class EventWaiter:
    """Helper class that encapsulates conditional waiting"""

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    async def wait_single(self, event: asyncio.Event, event_name: str, timeout: Optional[float] = None) -> bool:
        """
        Wait for a single event.
        Returns True if event is triggered, False if timeout.
        """
        if timeout is None:
            timeout = self.timeout

        event.clear()
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            logger.debug(f"Event '{event_name}' triggered")
            event.clear()  # Clear immediately to avoid immediate return
            return True
        except asyncio.TimeoutError:
            logger.debug(f"Event '{event_name}' timeout after {timeout}s")
            return False

    async def wait_any(
        self, events: list[tuple[asyncio.Event, str]], timeout: Optional[float] = None, log_prefix: str = ""
    ) -> Optional[str]:
        """
        Wait for any one of multiple events.
        Returns the triggered event name, None if timeout.

        Args:
            events: [(event, name), ...] List of events and names
            timeout: Timeout in seconds
            log_prefix: Log prefix

        Returns:
            The triggered event name, None if timeout
        """
        if timeout is None:
            timeout = self.timeout

        # Clear all events
        for event, _ in events:
            event.clear()

        # Create task mapping
        tasks = []
        task_to_event = {}
        for event, name in events:
            task = asyncio.create_task(event.wait(), name=name)
            tasks.append(task)
            task_to_event[task] = (event, name)

        try:
            done, pending = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)

            # Check which task completed
            if done:
                completed_task = next(iter(done))
                event, event_name = task_to_event[completed_task]
                logger.debug(f"{log_prefix}Event '{event_name}' completed")

                # Clear completed event
                event.clear()

                # Cancel pending tasks
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

                return event_name
            else:
                # Timeout
                logger.debug(f"{log_prefix}Wait timeout after {timeout}s")
                # Cancel all tasks
                for task in tasks:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                return None

        except Exception as e:
            logger.error(f"{log_prefix}Unexpected error while waiting: {e}")
            # Cancel all tasks
            for task in tasks:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            return None
