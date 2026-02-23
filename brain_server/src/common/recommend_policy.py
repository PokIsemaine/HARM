from dataclasses import dataclass

from scheduler.common.stage_resource import StageResource


@dataclass
class RecommendPolicy:
    vm_counts: dict[int, int]
    vm_specs_idx: dict[int, int]
    vm_specs_name: dict[int, str]
    stage_predict_execution_time: dict[int, float]  # stage_id -> stage execution time in ms
    stage_predict_start_times: dict[
        int, int
    ]  # stage_id -> stage start times relative to request_timestamp time difference, unit: ms
    job_cost: float
    job_execution_time: int  # Execution time in milliseconds

    def get_stage_recommendation(self, stage_id: int) -> tuple[StageResource, int]:
        vm_spec_idx = self.vm_specs_idx[stage_id]
        vm_count = self.vm_counts[stage_id]
        vm_spec_name = self.vm_specs_name[stage_id]
        return (
            StageResource(vm_spec_idx=vm_spec_idx, vm_spec_name=vm_spec_name, vm_count=vm_count),
            self.stage_predict_start_times[stage_id],
        )
