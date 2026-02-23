import enum
import json
from pathlib import Path
import time
from typing import Optional

from loguru import logger
import numpy as np

from common.recommend_policy import RecommendPolicy


class RecommendType(enum.Enum):
    SUBMIT = "submit"
    UPDATE = "update"


class RecommendPolicyTracker:
    def __init__(self, recommend_policies: list[RecommendPolicy]):
        self.recommend_policies = recommend_policies
        self.chosen_policy: Optional[RecommendPolicy] = None
        self.recommend_success: bool = False

    def set_best_policy(self, best_policy: RecommendPolicy):
        self.chosen_policy = best_policy


class RecommendResourceRecord:
    def __init__(self, job_id: str, record_id: int, recommend_type: RecommendType):
        self.job_id = job_id
        self.record_id = record_id
        self.recommend_type = recommend_type

        self.start_time = time.time()

    def end(self, recommend_policy_tracker: RecommendPolicyTracker) -> float:
        self.recommend_policy_tracker = recommend_policy_tracker
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        return self.duration


class JobRecommendResourceTracker:
    def __init__(self, job_id: str, job_record_name: str, output_path: Path):
        self.job_id = job_id
        self.job_record_name = job_record_name
        self.records: dict[int, RecommendResourceRecord] = {}
        self.current_track_record: Optional[int] = None
        self.record_counter = 0
        self.output_path = output_path

    def start_record(self, recommend_type: RecommendType) -> int:
        self.record_counter += 1
        record = RecommendResourceRecord(self.job_id, self.record_counter, recommend_type)
        self.records[self.record_counter] = record
        self.current_track_record = self.record_counter
        return self.record_counter

    def end_record(self, recommend_policy_tracker: RecommendPolicyTracker) -> float:
        record_id = self.current_track_record
        if record_id is None:
            raise ValueError("No active record to end.")
        record = self.records.get(record_id)
        if not record:
            raise ValueError(f"Record ID {record_id} not found.")
        duration = record.end(recommend_policy_tracker)
        self._save_jsonl(self.output_path, record_id)
        return duration

    def _convert_to_serializable(self, obj):
        """Convert numpy arrays and other non-serializable objects to serializable format"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        else:
            return obj

    def _save_jsonl(self, output_path: Path, record_id: int):
        record = self.records.get(record_id)
        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)

        if not record:
            raise ValueError(f"Record ID {record_id} not found.")

        with output_path.open("a", encoding="utf-8") as f:
            record_data = {
                "job_id": self.job_id,
                "job_record_name": self.job_record_name,
                "record_id": record_id,
                "recommend_type": record.recommend_type.value,
                "start_time": record.start_time,
                "end_time": getattr(record, "end_time", None),
                "duration": getattr(record, "duration", None),
                "recommend_policies": [
                    {
                        "vm_counts": self._convert_to_serializable(policy.vm_counts),
                        "vm_specs_idx": self._convert_to_serializable(policy.vm_specs_idx),
                        "vm_specs_name": policy.vm_specs_name,
                        "job_cost": self._convert_to_serializable(policy.job_cost),
                        "job_execution_time": self._convert_to_serializable(policy.job_execution_time),
                    }
                    for policy in record.recommend_policy_tracker.recommend_policies
                ]
                if hasattr(record, "recommend_policy_tracker") and record.recommend_policy_tracker
                else [],
                "chosen_policy": {
                    "vm_counts": self._convert_to_serializable(record.recommend_policy_tracker.chosen_policy.vm_counts),
                    "vm_specs_idx": self._convert_to_serializable(
                        record.recommend_policy_tracker.chosen_policy.vm_specs_idx
                    ),
                    "vm_specs_name": record.recommend_policy_tracker.chosen_policy.vm_specs_name,
                    "job_cost": self._convert_to_serializable(record.recommend_policy_tracker.chosen_policy.job_cost),
                    "job_execution_time": self._convert_to_serializable(
                        record.recommend_policy_tracker.chosen_policy.job_execution_time
                    ),
                }
                if hasattr(record, "recommend_policy_tracker")
                and record.recommend_policy_tracker
                and record.recommend_policy_tracker.chosen_policy
                else None,
            }

            # First convert entire record_data to ensure all numpy objects are converted
            record_data = self._convert_to_serializable(record_data)

            logger.debug(f"Writing recommend resource record to {output_path}: {record_data}")
            f.write(json.dumps(record_data, ensure_ascii=False) + "\n")


class RecommendResourceTracker:
    def __init__(self, output_dir: Path):
        self.job_records: dict[str, JobRecommendResourceTracker] = {}
        self.output_dir = output_dir

    def start_record(self, job_id: str, job_record_name: str, recommend_type: RecommendType) -> int:
        logger.debug(f"RecommendResourceTracker Starting record for job_id: {job_id}, type: {recommend_type}")
        job_tracker = JobRecommendResourceTracker(
            job_id, job_record_name, self.output_dir / f"{job_record_name}_{job_id}_rr.jsonl"
        )
        if job_id not in self.job_records:
            self.job_records[job_id] = job_tracker

        return self.job_records[job_id].start_record(recommend_type)

    def end_record(self, job_id: str, recommend_policy_tracker: RecommendPolicyTracker) -> float:
        logger.debug(f"RecommendResourceTracker Ending record for job_id: {job_id}")
        job_tracker = self.job_records.get(job_id, None)
        if not job_tracker:
            raise ValueError(f"Job ID {job_id} not found.")
        return job_tracker.end_record(recommend_policy_tracker)
