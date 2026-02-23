import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger
from common.bs_config import BSConfig
from common.job_info import JobInfo
from common.stage_operators import OperatorMetric, StageOperators
from predict_model.feature_util.feature_builder import OpCardFeatureBuilder
from predict_model.model_manager import get_model_manager
from scheduler.common.stage_resource import StageResource


@dataclass
class JobStateUpdateResult:
    job_id: str
    update_stage_ids: list[int]
    update_stage_ecs_instance_ids: dict[int, list[str]]
    resource_free_stage_ids: list[int]
    exist_stage_op_update_reached_threshold: bool = False

    def __repr__(self):
        return f"JobStateUpdateResult(job_id={self.job_id}, update_stage_ids={self.update_stage_ids}, update_stage_ecs_instance_ids={self.update_stage_ecs_instance_ids}, resource_free_stage_ids={self.resource_free_stage_ids}, exist_stage_op_update_reached_threshold={self.exist_stage_op_update_reached_threshold})"


class ScheduleJobState:
    def __init__(
        self, config: BSConfig, job_id: str, job_info: JobInfo, recommend_resource: dict[int, StageResource] = {}
    ):
        self.config: BSConfig = config
        self.job_id: str = job_id
        self.job_info: JobInfo = job_info
        # stage_id -> stage_resource
        self.recommend_resource: dict[int, StageResource] = recommend_resource
        self.stage_predict_execution_time: dict[int, float] = {}  # stage -> predicted_runtime(ms)
        self.stage_predict_start_times: dict[
            int, int
        ] = {}  # stage -> predicted start time (ms), relative to request_timestamp, request_timestamp + start_time = absolute timestamp
        self.job_predict_latency: Optional[float] = (
            None  # Job latency prediction (ms), affected by request_timestamp and successful time (will wait for resources)
        )
        self.job_predict_runtime: Optional[float] = None  # Job runtime prediction (ms)
        self.job_predict_cost: Optional[float] = None  # Only affected by stage_predict_execution_time
        self.request_timestamp: Optional[float] = None  # Record request timestamp for resources
        self.first_recommendation_completed: bool = False
        self.stage_cold_start_times: dict[int, int] = {}  # stage_id -> cold start time in ms
        self.cold_start_coefficient: dict[int, float] = {}  # stage_id -> cold start time coefficient

    def finish_first_recommendation(self):
        self.first_recommendation_completed = True

    def get_remaining_max_dop(self) -> Optional[int]:
        """
        Calculate the remaining maximum parallelism of the job (simulating SCOPE)
        That is, the maximum width of the plan tree after removing stages that have succeeded
        SCOPE assumes all stages have the same execution time, so stages in the same "layer" can run simultaneously

        Example:
        stage 1[4]    stage 2[6]
            |              |
        stage3[5]----- stage 4[4]
                |
                stage 5[3]
        [] indicates the number of resources used by that stage self.recommend_resource[stage_id].vm_count
        Initial max parallelism is 11 (stage2 + stage3)
        Assuming stage 1 has completed successfully, remaining max parallelism is 11(stage2 + stage3)
        Assuming stage 2 also completed successfully, remaining max parallelism is 9 (stage3 + stage4)
        Assuming stage 4 also completed successfully, remaining max parallelism is 5 (stage3)
        Assuming stage 3 also completed successfully, remaining max parallelism is 3 (stage5)
        And so on

        But in actual execution, different stages may have different execution times, and completed stages need to wait for subsequent stages to read data before releasing resources
        Therefore, we remove resources of stages that have succeeded and are allowed to release, while also considering the maximum resource usage of actually running stages
        """

        # Group remaining stages by level and calculate parallelism for each level
        level_dop: dict[int, int] = {}

        for stage_id, level in self.job_info.stage_levels.items():
            # Skip already succeeded stages
            if self.job_info.is_success_stage(stage_id):
                continue

            # Get the stage's resource count
            stage_resource = self.recommend_resource.get(stage_id)
            if stage_resource is None:
                logger.warning(f"Stage resource not found for stage {stage_id} in job {self.job_id}.")
                return None
            vm_count = stage_resource.vm_count

            logger.debug(f"Stage {stage_id} at level {level} has vm_count {vm_count} for job {self.job_id}.")

            # Accumulate to corresponding level
            level_dop[level] = level_dop.get(level, 0) + vm_count

        # Return max parallelism among all levels
        max_level_dop = max(level_dop.values()) if level_dop else 0

        running_stages = self.job_info.running_stages()
        success_but_cannot_free_stages = self.job_info.success_but_cannot_free_stages()
        real_need_dop = 0
        for stage_id in running_stages:
            stage_resource = self.recommend_resource.get(stage_id)
            if stage_resource is None:
                logger.warning(f"Stage resource not found for running stage {stage_id} in job {self.job_id}.")
                return None
            real_need_dop += stage_resource.vm_count
            logger.debug(f"Running stage {stage_id} has vm_count {stage_resource.vm_count} for job {self.job_id}.")
        for stage_id in success_but_cannot_free_stages:
            stage_resource = self.recommend_resource.get(stage_id)
            if stage_resource is None:
                logger.warning(
                    f"Stage resource not found for success but cannot free stage {stage_id} in job {self.job_id}."
                )
                return None
            real_need_dop += stage_resource.vm_count
            logger.debug(
                f"Success but cannot free stage {stage_id} has vm_count {stage_resource.vm_count} for job {self.job_id}."
            )

        logger.debug(f"Job {self.job_id} remaining max_dop by level: {max_level_dop}, real need dop: {real_need_dop}")
        return max(real_need_dop, max_level_dop)

    def get_job_info(self) -> JobInfo:
        return self.job_info

    def estimate(self) -> tuple[float, float, float]:
        return self.estimate_job_latency(), self.estimate_job_runtime(), self.estimate_job_cost()

    def estimate_job_latency(self) -> float:
        """
        Estimate job latency and calculate start timestamp for each stage
        """
        self.job_predict_latency = self._calculate_stage_timestamps()
        return self.job_predict_latency

    def estimate_job_runtime(self) -> float:
        """
        Calculate total job runtime
        example:
        1-2-|-3
            |-4
        ------------------------------
        1 predict execution time 100ms
        2 predict execution time 200ms
        3 predict execution time 300ms
        4 predict execution time 400ms
        ------------------------------
        predict start timestamp:
        stage 3: 0ms
        stage 4: 0ms
        stage 2: 400ms
        stage 1: 600ms
        ------------------------------
        job predict execution time: 700ms
        """
        memo_finish_time_ms: dict[int, float] = {}

        def finish_time_ms(stage_id: int) -> float:
            if stage_id in memo_finish_time_ms:
                return memo_finish_time_ms[stage_id]
            exec_time = self.stage_predict_execution_time.get(stage_id)
            if exec_time is None:
                logger.error(f"Stage {stage_id} has no predicted execution time.")
                raise RuntimeError(f"Stage {stage_id} has no predicted execution time.")
            deps = self.job_info.stage_dependencies.get(stage_id, [])
            max_dep_finish = 0.0
            for dep in deps:
                dep_id = dep.stage_id
                max_dep_finish = max(max_dep_finish, finish_time_ms(dep_id))
            total_finish = max_dep_finish + float(exec_time)
            memo_finish_time_ms[stage_id] = total_finish
            return total_finish

        job_predict_runtime = 0.0
        try:
            root_id = self.job_info.get_root_stage_id()
            job_predict_runtime = float(finish_time_ms(root_id))
        except Exception:
            # If no root node info, take max of all stage completion times
            for sid in getattr(self.job_info, "stage_topological_order", []):
                job_predict_runtime = max(job_predict_runtime, float(finish_time_ms(sid)))

        self.job_predict_runtime = job_predict_runtime
        return self.job_predict_runtime

    def _calculate_stage_timestamps(self) -> float:
        job_predict_latency_time = 0.0
        for curr_stage_id in self.job_info.stage_topological_order:
            dep_stages = self.job_info.stage_dependencies.get(curr_stage_id, [])
            curr_stage_predict_start_time_ms = 0
            for dep_stage in dep_stages:
                dep_stage_execution_time_ms = self.stage_predict_execution_time.get(dep_stage.stage_id, None)
                if dep_stage_execution_time_ms is None:
                    logger.error(f"Stage {dep_stage.stage_id} has no predicted execution time.")
                    raise RuntimeError(f"Stage {dep_stage.stage_id} has no predicted execution time.")
                dep_stage_predict_start_time_ms = self.stage_predict_start_times.get(dep_stage.stage_id, None)
                if dep_stage_predict_start_time_ms is None:
                    logger.error(
                        f"Dependency stage {dep_stage.stage_id} start timestamp not found for job {self.job_id}."
                    )
                    raise RuntimeError(f"Dependency stage {dep_stage.stage_id} start timestamp not found.")
                if self.job_info.is_success_stage(dep_stage.stage_id):
                    dep_stage_completion_time_ms = int(
                        (self.job_info.success_stages[dep_stage.stage_id] - self.request_timestamp) * 1000
                    )
                else:
                    dep_stage_completion_time_ms = int(dep_stage_predict_start_time_ms + dep_stage_execution_time_ms)
                curr_stage_cold_start_time_ms = self.stage_cold_start_times.get(curr_stage_id, 0)
                curr_stage_predict_start_time_ms = max(
                    curr_stage_predict_start_time_ms, dep_stage_completion_time_ms + curr_stage_cold_start_time_ms
                )
            self.stage_predict_start_times[curr_stage_id] = curr_stage_predict_start_time_ms

            if curr_stage_id == self.job_info.get_root_stage_id():
                root_stage_execution_time_ms = self.stage_predict_execution_time.get(curr_stage_id, None)
                if root_stage_execution_time_ms is None:
                    logger.error(f"Root stage {curr_stage_id} has no predicted execution time.")
                    raise RuntimeError(f"Root stage {curr_stage_id} has no predicted execution time.")
                job_predict_latency_time = curr_stage_predict_start_time_ms + root_stage_execution_time_ms
        return job_predict_latency_time

    def get_stage_predict_start_timestamp(self, stage_id: int) -> Optional[int]:
        if self.request_timestamp is None:
            logger.error(f"Request timestamp is not set for job {self.job_id}, cannot get absolute start time.")
            raise RuntimeError("Request timestamp is not set.")
        stage_predict_start_time = self.stage_predict_start_times.get(stage_id, None)
        if stage_predict_start_time is None:
            logger.error(f"Stage {stage_id} has no predicted start time for job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} has no predicted start time.")
        return self.request_timestamp + stage_predict_start_time / 1000

    def estimate_job_cost(self) -> float:
        job_cost = 0.0
        for stage_id, stage_resource in self.recommend_resource.items():
            if stage_resource is None:
                logger.error(f"Stage resource not found for stage {stage_id} in job {self.job_id}.")
                raise RuntimeError(f"Stage resource not found for stage {stage_id}.")
            stage_predict_execution_time_ms = self.stage_predict_execution_time.get(stage_id)
            if stage_predict_execution_time_ms is None:
                logger.error(f"Predicted execution time not found for stage {stage_id} in job {self.job_id}.")
                raise RuntimeError(f"Predicted execution time not found for stage {stage_id}.")
            job_cost += (
                stage_resource.vm_price_per_second * stage_resource.vm_count * stage_predict_execution_time_ms / 1000
            )

        self.job_predict_cost = job_cost
        return self.job_predict_cost

    def get_stage_cold_start_time(self, stage_id: int) -> Optional[int]:
        """
        return stage cold start time in ms
        """
        if stage_id not in self.job_info.scheduled_stages:
            logger.warning(f"Stage {stage_id} has not been scheduled for job {self.job_id}.")
            return None
        if stage_id not in self.job_info.schedule_requested_stages:
            logger.warning(f"Stage {stage_id} has no schedule request timestamp for job {self.job_id}.")
            return None
        logger.debug(
            f"Stage {stage_id} scheduled at {self.job_info.scheduled_stages[stage_id]}, requested at {self.job_info.schedule_requested_stages[stage_id]} for job {self.job_id}."
        )
        logger.debug(
            f"Stage {stage_id} cold start time_ms: {(self.job_info.scheduled_stages[stage_id] - self.job_info.schedule_requested_stages[stage_id]) * 1000} ms for job {self.job_id}"
        )
        return int(
            (self.job_info.scheduled_stages[stage_id] - self.job_info.schedule_requested_stages[stage_id]) * 1000
        )

    def get_stage_real_runtime(self, stage_id: int) -> Optional[int]:
        """
        return stage real runtime in ms
        """
        if stage_id not in self.job_info.scheduled_stages:
            logger.warning(f"Stage {stage_id} has not been scheduled for job {self.job_id}.")
            return None
        if stage_id not in self.job_info.success_stages:
            logger.warning(f"Stage {stage_id} is not successful for job {self.job_id}.")
            return None
        logger.debug(
            f"Stage {stage_id} scheduled at {self.job_info.scheduled_stages[stage_id]}, succeeded at {self.job_info.success_stages[stage_id]} for job {self.job_id}."
        )
        logger.debug(
            f"Stage {stage_id} real runtime_ms: {(self.job_info.success_stages[stage_id] - self.job_info.scheduled_stages[stage_id]) * 1000} ms for job {self.job_id}"
        )
        return int((self.job_info.success_stages[stage_id] - self.job_info.scheduled_stages[stage_id]) * 1000)

    def update_stage_to_success(self, stage_id: int, operator_metrics: Optional[dict[int, OperatorMetric]] = None):
        """
        Update stage status to success and update stage metrics.
        If operator_metrics is None, do not update metrics.
        """
        exist_stage_op_update_reached_threshold = False
        self.job_info.update_stage_to_success(stage_id)
        if operator_metrics:
            self.job_info.update_stage_metrics(stage_id, operator_metrics)
            if not self.config.enable_mock_predict and self.config.model_dir:
                self.word2vec_model_path = self.config.model_dir / "word2vec.model"
                self.tokenizer_path = self.config.model_dir / "word2vec_tokenizer.json"
                self.op_card_feature_builder = OpCardFeatureBuilder(self.word2vec_model_path, self.tokenizer_path)
                model_manager = get_model_manager()
                if not model_manager.is_loaded():
                    logger.info(f"Initialize model manager, loading model directory: {self.config.model_dir}")
                    model_manager.initialize(Path(self.config.model_dir))
                self.op_card_model = model_manager.get_op_card_model()
                exist_stage_op_update_reached_threshold = self.job_info.update_op_card_predict(
                    self.op_card_feature_builder, self.op_card_model
                )
        # Set real stage time
        stage_real_time_ms = self.get_stage_real_runtime(stage_id)
        if stage_real_time_ms is None:
            logger.error(f"Cannot get real runtime for stage {stage_id} in job {self.job_id}.")
            raise ValueError(f"Cannot get real runtime for stage {stage_id} in job {self.job_id}.")
        self.stage_predict_execution_time[stage_id] = stage_real_time_ms
        if stage_id == self.job_info.get_root_stage_id():
            # Set real job execution time and cost
            self.job_predict_latency, self.job_predict_runtime, self.job_predict_cost = self.estimate()
        else:
            self.job_predict_cost = None
            self.job_predict_latency = None
            self.job_predict_runtime = None
        return exist_stage_op_update_reached_threshold

    def update_stage_to_resolved(self, stage_id: int, stage_operators: StageOperators):
        self.job_info.update_stage_to_resolved(stage_id)
        self.job_info.update_stage_operators(stage_id, stage_operators)
        self.job_predict_cost = None
        self.job_predict_latency = None
        self.job_predict_runtime = None

    def get_stage_dependencies(self, stage_id: int) -> list[int]:
        """
        Get all dependent stage_id list for the specified stage_id.
        """
        dep_stages = self.job_info.stage_dependencies.get(stage_id, [])
        if not dep_stages:
            return []
        return [stage.stage_id for stage in dep_stages]

    def is_root_stage(self, stage_id: int) -> bool:
        return self.job_info.get_root_stage_id() == stage_id

    def __repr__(self):
        return f"ScheduleJobState(job_id={self.job_id}, job_info={self.job_info}, recommend_resource={self.recommend_resource}, job_predict_latency={self.job_predict_latency}, job_predict_runtime={self.job_predict_runtime}, job_predict_cost={self.job_predict_cost})"

    def dump(self, update_stage_id: Optional[int] = None):
        # Output to self.config.run_data_dir/job_state_data/
        # Each stage's info as columns: s1_vm_spec_name, s1_vm_count, s1_predict_time, s1_predict_cost, s2_vm_spec_name, s2_vm_count, s2_predict_time, s2_predict_cost...
        # Dump on each update for tracking

        # Create output directory
        output_dir = self.config.run_data_dir / "job_state_data"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Output file path
        output_file = output_dir / f"{self.job_info.job_record_name}_{self.job_id}.csv"

        # Check if file exists, decide whether to write header
        file_exists = output_file.exists()

        # Prepare data row
        row_data: dict[str, str | float | int | None] = {
            "update_stage_id": update_stage_id,
            "job_predict_latency": self.job_predict_latency,
            "job_predict_runtime": self.job_predict_runtime,
            "job_predict_cost": self.job_predict_cost,
        }

        # Add columns for each stage
        stage_ids = (
            sorted(self.job_info.stages.keys())
            if hasattr(self.job_info.stages, "keys")
            else sorted(self.job_info.stages)
        )

        for stage_id in stage_ids:
            stage_resource = self.recommend_resource.get(stage_id)
            stage_predict_time = self.stage_predict_execution_time.get(stage_id)
            actual_vm_spec_name = self.job_info.stage_actual_vm_spec_names.get(stage_id)
            actual_vm_count = self.job_info.stage_actual_vm_counts.get(stage_id)
            stage_schedule_requested = self.job_info.schedule_requested_stages.get(stage_id)
            stage_scheduled_time = self.job_info.scheduled_stages.get(stage_id)
            stage_success_time = self.job_info.success_stages.get(stage_id)
            stage_cold_start = self.get_stage_cold_start_time(stage_id)
            stage_real_exec_time = self.get_stage_real_runtime(stage_id)

            # Calculate stage cost
            stage_predict_cost = None
            if stage_resource and stage_predict_time is not None:
                stage_predict_cost = (
                    stage_resource.vm_price_per_second * stage_resource.vm_count * stage_predict_time / 1000
                )

            # Add this stage's columns
            row_data[f"s{stage_id}_vm_spec_name"] = stage_resource.vm_spec_name if stage_resource else None
            row_data[f"s{stage_id}_vm_count"] = stage_resource.vm_count if stage_resource else None
            row_data[f"s{stage_id}_actual_vm_spec_name"] = actual_vm_spec_name
            row_data[f"s{stage_id}_actual_vm_count"] = actual_vm_count
            row_data[f"s{stage_id}_predict_time"] = stage_predict_time
            row_data[f"s{stage_id}_predict_cost"] = stage_predict_cost
            row_data[f"s{stage_id}_schedule_requested"] = stage_schedule_requested
            row_data[f"s{stage_id}_scheduled_time"] = stage_scheduled_time
            row_data[f"s{stage_id}_success_time"] = stage_success_time
            row_data[f"s{stage_id}_cold_start"] = stage_cold_start
            row_data[f"s{stage_id}_real_exec_time"] = stage_real_exec_time

        # Build fieldnames list
        fieldnames = ["update_stage_id", "job_predict_latency", "job_predict_runtime", "job_predict_cost"]
        for stage_id in stage_ids:
            fieldnames.extend(
                [
                    f"s{stage_id}_vm_spec_name",
                    f"s{stage_id}_vm_count",
                    f"s{stage_id}_actual_vm_spec_name",
                    f"s{stage_id}_actual_vm_count",
                    f"s{stage_id}_predict_time",
                    f"s{stage_id}_predict_cost",
                    f"s{stage_id}_schedule_requested",
                    f"s{stage_id}_scheduled_time",
                    f"s{stage_id}_success_time",
                    f"s{stage_id}_cold_start",
                    f"s{stage_id}_real_exec_time",
                ]
            )

        try:
            with open(output_file, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

                # Write header if file doesn't exist or is empty
                if not file_exists or output_file.stat().st_size == 0:
                    writer.writeheader()

                writer.writerow(row_data)

            logger.info(f"Job state dumped to {output_file} (update_stage_id: {update_stage_id})")

        except Exception as e:
            logger.error(f"Failed to dump job state for job {self.job_id}: {e}")
            raise
