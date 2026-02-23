from dataclasses import dataclass
from common.stage_operators import StageOperators


@dataclass
class StageInfo:
    def __init__(self, stage_id: int, output_links: list[int], operators: StageOperators, stage_partitions: int):
        self.stage_id = stage_id
        self.output_links = output_links
        self.operators = operators
        self.stage_partitions = stage_partitions
        self.schedule_timestamp = None
        self.schedule_request_timestamp = None
        self.success_timestamp = None

    def __repr__(self):
        return f"StageInfo(stage_id={self.stage_id}, output_links={self.output_links}, operators={self.operators}, stage_partitions={self.stage_partitions}, schedule_timestamp={self.schedule_timestamp}, success_timestamp={self.success_timestamp})"

    @property
    def cold_start_time(self):
        if self.schedule_request_timestamp and self.schedule_timestamp:
            return self.schedule_timestamp - self.schedule_request_timestamp
        return None

    @property
    def execution_time(self):
        if self.schedule_timestamp and self.success_timestamp:
            return self.success_timestamp - self.schedule_timestamp
        return None
