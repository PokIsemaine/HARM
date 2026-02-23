from dataclasses import dataclass
from enum import Enum
import time
from typing import Optional
from loguru import logger
from common.stage_info import StageInfo
from common.stage_operators import OperatorMetric, StageOperators, parse_stage_operators


@dataclass
class QueryContext:
    id: int
    query_id: int
    query_name: str
    sql: str

    def __repr__(self) -> str:
        return f"QueryContext(id={self.id}, query_id={self.query_id}, query_name={self.query_name}, sql={self.sql})"


class BenchmarkType(Enum):
    TPCH = 0
    TPCDS = 1
    CLICKBENCH = 2

    def __repr__(self) -> str:
        match self:
            case BenchmarkType.TPCH:
                return "BenchmarkType.TPCH"
            case BenchmarkType.TPCDS:
                return "BenchmarkType.TPCDS"
            case BenchmarkType.CLICKBENCH:
                return "BenchmarkType.CLICKBENCH"
            case _:
                return f"BenchmarkType.UNKNOWN({self.value})"


@dataclass
class BenchmarkContext:
    benchmark_type: BenchmarkType
    benchmark_name: str
    sf: int
    partition_count: int

    def __repr__(self) -> str:
        return f"BenchmarkContext(benchmark_type={self.benchmark_type}, benchmark_name={self.benchmark_name}, sf={self.sf}, partition_count={self.partition_count})"


@dataclass
class ResourceContext:
    vm_type_name: str
    stage_vm_count: int

    def __repr__(self) -> str:
        return f"ResourceContext(vm_type_name={self.vm_type_name}, stage_vm_count={self.stage_vm_count})"


@dataclass
class ConstraintsContext:
    expect_min_runtime: Optional[float] = None
    expect_max_runtime: Optional[float] = None
    expect_min_cost: Optional[float] = None
    expect_max_cost: Optional[float] = None

    def __repr__(self) -> str:
        return (
            f"ConstraintsContext(expect_min_runtime={self.expect_min_runtime}, "
            f"expect_max_runtime={self.expect_max_runtime}, "
            f"expect_min_cost={self.expect_min_cost}, "
            f"expect_max_cost={self.expect_max_cost})"
        )


class SubmitMode(Enum):
    PREPARE = 0
    COLLECT = 1
    EXECUTE = 2

    def __repr__(self) -> str:
        match self:
            case SubmitMode.PREPARE:
                return "SubmitMode.PREPARE"
            case SubmitMode.COLLECT:
                return "SubmitMode.COLLECT"
            case SubmitMode.EXECUTE:
                return "SubmitMode.EXECUTE"
            case _:
                return f"SubmitMode.UNKNOWN({self.value})"


@dataclass
class CustomResourceConfig:
    stage_id: int
    vm_type_name: str
    stage_vm_count: int


@dataclass
class SubmitContext:
    submit_mode: SubmitMode
    query_context: Optional[QueryContext]
    benchmark_context: Optional[BenchmarkContext]
    resource_context: Optional[ResourceContext]
    custom_resource_configs: Optional[dict[int, CustomResourceConfig]]
    constraints_context: Optional[ConstraintsContext]

    def __repr__(self) -> str:
        return (
            f"SubmitContext(submit_mode={self.submit_mode}, "
            f"query_context={self.query_context}, "
            f"benchmark_context={self.benchmark_context}, "
            f"resource_context={self.resource_context}, "
            f"custom_resource_configs={self.custom_resource_configs}, "
            f"constraints_context={self.constraints_context})"
        )


class JobInfo:
    def __init__(self, job_id: str, stages: dict[int, StageInfo], submit_context: SubmitContext):
        self.job_id: str = job_id
        self.stages: dict[int, StageInfo] = stages
        self._submit_context: SubmitContext = submit_context
        self.success_stages: dict[int, float] = {}  # stage_id => success_timestamp
        self.can_run_stages: set[int] = set()  # List of stage_ids that can run
        self.scheduled_stages: dict[int, float] = {}  # stage_id => scheduled_timestamp
        self.schedule_requested_stages: dict[int, float] = {}  # stage_id => schedule_request_timestamp
        self.stage_actual_vm_spec_names: dict[int, str] = {}  # stage_id => actual vm spec name
        self.stage_actual_vm_counts: dict[int, int] = {}  # stage_id => actual vm count
        self.can_free_stages: set[int] = set()  # List of stage_ids that can be freed
        self.stage_dependencies: dict[int, list[StageInfo]] = {}
        self.stage_topological_order: list[int] = []
        self.stage_levels: dict[int, int] = {}
        self.root_stage_id: Optional[int] = None
        self._build_stage_dependency()

    def __repr__(self):
        return f"JobInfo(job_id={self.job_id}, stages={self.stages}, submit_context={self._submit_context})"

    # Job name used for collecting training data, identifies the specific query of a benchmark with specific specs
    @property
    def job_record_name(self) -> str:
        if self._submit_context.benchmark_context and self._submit_context.query_context:
            return f"{self._submit_context.benchmark_context.benchmark_name}_{self._submit_context.query_context.query_name}"
        return self.job_id

    @property
    def benchmark_name(self) -> str:
        if self._submit_context.benchmark_context:
            return self._submit_context.benchmark_context.benchmark_name
        return "UnknownBenchmark"

    @property
    def query_name(self) -> str:
        if self._submit_context.query_context:
            return self._submit_context.query_context.query_name
        return "UnknownQuery"

    @property
    def submit_context(self) -> SubmitContext:
        return self._submit_context

    def is_leaf_stage(self, stage_id: int) -> bool:
        stage_level = self.stage_levels.get(stage_id, None)
        if stage_level is None:
            logger.error(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        return stage_level == 0

    def get_leaf_stages(self) -> list[int]:
        return [stage_id for stage_id, level in self.stage_levels.items() if level == 0]

    def get_num_stages(self) -> int:
        return len(self.stages) if self.stages else 0

    def get_stage_info(self, stage_id: int) -> Optional[StageInfo]:
        """
        Get StageInfo for the specified stage_id
        """
        return self.stages.get(stage_id, None)

    def get_root_stage_id(self) -> int:
        if self.root_stage_id is not None:
            return self.root_stage_id
        if not self.stages or len(self.stages) == 0:
            logger.error(f"Job {self.job_id} has no stages.")
            raise RuntimeError("No stages found in the job.")
        for stage_id, stage_info in self.stages.items():
            output_links = stage_info.output_links
            if not output_links or len(output_links) == 0:
                self.root_stage_id = stage_id
                break
        if self.root_stage_id is None:
            logger.error(f"Job {self.job_id} has no root stage.")
            raise RuntimeError("No root stage found in the job.")
        return self.root_stage_id

    def stage_can_run(self, stage_id: int) -> bool:
        return stage_id in self.can_run_stages

    def running_stages(self) -> list[int]:
        # Stages in can_run_stages but not in success_stages are currently running stages
        logger.debug(f"Job {self.job_id} can_run_stages: {self.can_run_stages}, success_stages: {self.success_stages}")
        return [stage_id for stage_id in self.can_run_stages if stage_id not in self.success_stages]

    def success_but_cannot_free_stages(self) -> list[int]:
        # Stages in success_stages but not in can_free_stages are successful but cannot be freed
        return [stage_id for stage_id in self.success_stages if stage_id not in self.can_free_stages]

    def _build_stage_dependency(self):
        if not self.stages:
            return

        """Build stage dependencies through output_links"""
        for stage_id, stage in self.stages.items():
            output_links = stage.output_links
            if not output_links or len(output_links) == 0:
                self.root_stage_id = stage_id
                continue
            for output_link in output_links:
                if output_link not in self.stage_dependencies:
                    self.stage_dependencies[output_link] = []
                self.stage_dependencies[output_link].append(stage)

        # Get topological sort
        # Calculate in-degree
        in_degree = {stage_id: 0 for stage_id in self.stages.keys()}
        for stage_id, stage_info in self.stages.items():
            for output_link in stage_info.output_links:
                if output_link in in_degree:
                    in_degree[output_link] += 1

        # Kahn's algorithm
        queue = [stage_id for stage_id, degree in in_degree.items() if degree == 0]
        self.can_run_stages = set(queue)
        self.stage_topological_order = []

        while queue:
            current_stage_id = queue.pop(0)
            self.stage_topological_order.append(current_stage_id)

            current_stage_info = self.get_stage_info(current_stage_id)
            if current_stage_info:
                for output_link in current_stage_info.output_links:
                    if output_link in in_degree:
                        in_degree[output_link] -= 1
                        if in_degree[output_link] == 0:
                            queue.append(output_link)

        # Check for circular dependencies
        if len(self.stage_topological_order) != len(self.stages):
            logger.error(f"Job {self.job_id}: Cycle detected in stage dependencies")
            raise RuntimeError("Cycle detected in stage dependencies")

        # Calculate level for each stage (starting from leaf nodes as 0)
        # Traverse in topological order (from leaf to root), ensure that when calculating a stage's level, all dependent stages' levels are already calculated
        for stage_id in self.stage_topological_order:
            dependencies = self.stage_dependencies.get(stage_id, [])

            if not dependencies:
                # Leaf node (no dependencies), level is 0
                self.stage_levels[stage_id] = 0
            else:
                # Level = max(level of all dependent stages) + 1
                self.stage_levels[stage_id] = max(self.stage_levels.get(dep.stage_id, 0) for dep in dependencies) + 1

        logger.debug(f"Job {self.job_id} topological order: {self.stage_topological_order}")
        logger.debug(f"Job {self.job_id} stage levels: {self.stage_levels}")

    def get_stage_dependencies(self, stage_id: int) -> list[StageInfo]:
        """
        Get all dependent stage_ids for the specified stage_id
        """
        return self.stage_dependencies.get(stage_id, [])

    def update_stage_metrics(self, stage_id: int, operator_metrics: dict[int, OperatorMetric]):
        """
        Update StageInfo for the specified stage_id
        """
        stage_info = self.get_stage_info(stage_id)
        if stage_info is None:
            logger.exception(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        logger.debug(f"Before update, stage_info {stage_info}")
        for operator_id, metric in operator_metrics.items():
            stage_info.operators.update_op_metrics(operator_id, metric)
        logger.debug(f"After update metrics, stage_info {stage_info}")

    def update_stage_to_success(self, update_stage_id: int):
        """
        Update StageInfo for the specified stage_id to success state
        """
        if update_stage_id not in self.stages:
            logger.error(f"Stage {update_stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {update_stage_id} not found in job {self.job_id}.")
        if update_stage_id not in self.success_stages:
            self.success_stages[update_stage_id] = time.time()

            new_can_run_stages = set()
            for stage_id in self.stage_topological_order:
                if stage_id in self.success_stages or stage_id in self.can_run_stages:
                    continue
                dependencies = self.get_stage_dependencies(stage_id)
                if all(dep.stage_id in self.success_stages for dep in dependencies):
                    new_can_run_stages.add(stage_id)
            self.can_run_stages.update(new_can_run_stages)
            logger.info(
                f"Stage {update_stage_id} marked as success for job {self.job_id}, add new can_run_stages: {new_can_run_stages}."
            )
        else:
            logger.warning(f"Stage {update_stage_id} is already marked as success for job {self.job_id}.")

    def get_success_stage_ids(self):
        return self.success_stages.keys()

    def is_success_job(self) -> bool:
        return len(self.success_stages) == len(self.stages)

    def is_success_stage(self, stage_id: int) -> bool:
        """
        Check if the specified stage_id is in success state
        """
        return stage_id in self.success_stages

    def can_free_stage(self, stage_id: int) -> bool:
        """
        Check if the specified stage_id can be freed
        """
        return stage_id in self.can_free_stages

    def allow_free_stage(self, stage_id: int):
        """
        Allow the specified stage_id to enter the can-free state
        """
        if stage_id not in self.stages:
            logger.error(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        if stage_id not in self.success_stages:
            logger.error(f"Stage {stage_id} is not in success state for job {self.job_id}, cannot mark as can free.")
            raise RuntimeError(
                f"Stage {stage_id} is not in success state for job {self.job_id}, cannot mark as can free."
            )
        self.can_free_stages.add(stage_id)
        logger.info(f"Stage {stage_id} marked as can free for job {self.job_id}.")

    def update_stage_to_resolved(self, stage_id: int):
        """
        Update StageInfo for the specified stage_id to resolved state
        """
        if stage_id not in self.stages:
            logger.error(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        # Additional logic can be added here to handle resolved state updates
        logger.info(f"Stage {stage_id} marked as resolved for job {self.job_id}.")

    def update_stage_operators(self, stage_id: int, stage_operators: StageOperators):
        """
        Update operators in StageInfo for the specified stage_id
        """
        stage_info = self.get_stage_info(stage_id)
        if stage_info is None:
            logger.error(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        logger.debug(f"Before update, stage_info {stage_info}")
        stage_info.operators = stage_operators
        # logger.debug(f"After update stage operat, stage_info {stage_info}")

    def update_stage_to_scheduled(self, stage_id: int):
        """
        Update StageInfo for the specified stage_id to scheduled state
        """
        if stage_id not in self.stages:
            logger.error(f"Stage {stage_id} not found in job {self.job_id}.")
            raise RuntimeError(f"Stage {stage_id} not found in job {self.job_id}.")
        # May be updated multiple times, use the last update time
        self.scheduled_stages[stage_id] = time.time()

    def update_op_card_predict(self, op_card_feature_builder, op_card_model) -> bool:
        exist_stage_op_update_reached_threshold = False
        for stage_id in self.stage_topological_order:
            if self.is_success_stage(stage_id):
                continue
            if self.update_stage_op_card_predict(stage_id, op_card_feature_builder, op_card_model):
                exist_stage_op_update_reached_threshold = True
        return exist_stage_op_update_reached_threshold

    def update_stage_op_card_predict(self, stage_id: int, op_card_feature_builder, op_card_model) -> bool:
        """
        Only update operator card for the specified stage_id.
        Returns bool: Whether the difference between the updated operator's predicted value and the original predicted value exceeds the threshold.
        """
        op_input_stages = self.stages[stage_id].operators.op_input_stages
        input_stage_to_op = {input_stage: op_id for op_id, input_stage in op_input_stages.items()}
        # Get the latest predict for dependent stages, update input operator metrics
        for dep_stage in self.stage_dependencies.get(stage_id, []):
            dep_predict_metrics = dep_stage.operators.get_stage_metrics()
            update_op_id = input_stage_to_op.get(dep_stage.stage_id, None)
            if update_op_id is None:
                raise ValueError(f"Update operator ID not found for stage {dep_stage.stage_id}")
            dep_predict_metrics.operator_id = update_op_id
            self.stages[stage_id].operators.update_op_metrics(update_op_id, dep_predict_metrics)
        return self.stages[stage_id].operators.update_op_card_predict(op_card_feature_builder, op_card_model)


def parse_schedule_job(request) -> JobInfo:
    stages = dict[int, StageInfo]()
    for stage in request.stages:
        stage_obj = StageInfo(
            stage_id=stage.stage_id,
            output_links=list(stage.output_links),
            operators=parse_stage_operators(stage),
            stage_partitions=stage.stage_partitions,
        )
        stages[stage_obj.stage_id] = stage_obj

    return JobInfo(
        job_id=request.job_id,
        submit_context=parse_submit_context(request.submit_context),
        stages=stages,
    )


def parse_submit_context(req_submit_context) -> SubmitContext:
    logger.debug(f"Parsing submit context: {req_submit_context}")
    return SubmitContext(
        submit_mode=SubmitMode(req_submit_context.submit_mode),
        query_context=QueryContext(
            id=req_submit_context.query_context.id,
            query_id=req_submit_context.query_context.query_id,
            query_name=req_submit_context.query_context.query_name,
            sql=req_submit_context.query_context.sql,
        )
        if req_submit_context.query_context
        else None,
        benchmark_context=BenchmarkContext(
            benchmark_type=BenchmarkType(req_submit_context.benchmark_context.benchmark_type),
            benchmark_name=req_submit_context.benchmark_context.benchmark_name,
            sf=req_submit_context.benchmark_context.sf,
            partition_count=req_submit_context.benchmark_context.partition_count,
        )
        if req_submit_context.benchmark_context
        else None,
        resource_context=ResourceContext(
            vm_type_name=req_submit_context.resource_context.vm_type_name,
            stage_vm_count=req_submit_context.resource_context.stage_vm_count,
        )
        if req_submit_context.resource_context
        else None,
        custom_resource_configs={
            custom_resource_config.stage_id: CustomResourceConfig(
                stage_id=custom_resource_config.stage_id,
                vm_type_name=custom_resource_config.vm_type_name,
                stage_vm_count=custom_resource_config.stage_vm_count,
            )
            for custom_resource_config in req_submit_context.custom_resource_configs.configs
        }
        if req_submit_context.custom_resource_configs
        else None,
        constraints_context=ConstraintsContext(
            expect_min_runtime=req_submit_context.constraints_context.expect_min_runtime,
            expect_max_runtime=req_submit_context.constraints_context.expect_max_runtime,
            expect_min_cost=req_submit_context.constraints_context.expect_min_cost,
            expect_max_cost=req_submit_context.constraints_context.expect_max_cost,
        )
        if req_submit_context.constraints_context
        else None,
    )
