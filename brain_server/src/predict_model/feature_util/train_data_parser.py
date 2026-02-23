import copy
import csv
from pathlib import Path
import re
from typing import Optional, Self

from loguru import logger
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial


from common.stage_operators import OperatorMetric, StageOperator, StageOperators
from predict_model.feature_util.feature_builder import (
    OpCardFeatureBuilder,
    StageRuntimeFeature,
    StageRuntimeFeatureBuilder,
)
from predict_model.feature_util.op_card_feature import OpCardFeature
from predict_model.models.card_model import OpCardModel
from server_resource.vm_type import get_idx_by_vm_type_name
from scheduler.common.stage_resource import StageResource


class StageTrainData:
    """StageTrainData contains StageOperators and StageResource"""

    def __init__(
        self,
        stage_id,
        submit_ops: StageOperators,
        success_ops: StageOperators,
        resource: StageResource,
        stage_runtime: float,
    ):
        self.stage_id = stage_id
        self.submit_ops = submit_ops
        self.success_ops = success_ops
        self.resource = resource
        self.stage_runtime = stage_runtime

    def __repr__(self):
        return f"<StageTrainData(submit_operators={len(self.submit_ops)}, success_operators={len(self.success_ops)}, resource={self.resource}, stage_runtime={self.stage_runtime})>"


class JobTrainData:
    def __init__(self, stage_train_datas: dict[int, StageTrainData]):
        self.stage_train_datas = stage_train_datas
        self.stage_topology = list[int]()
        # Execute from bottom up, larger depth is lower, topmost depth is 1
        self.stage_depth = dict[int, int]()
        self.max_depth = 0
        self.stage_dependencies = dict[int, list[StageTrainData]]()  # stage_id -> list of dependent StageTrainData
        self._build_stage_dependencies()

    def _build_stage_dependencies(self):
        """Build dependencies between stages, calculate depth and topological order"""
        # Initialize data structures
        stage_children = dict[int, set[int]]()  # stage_id -> set of child stage_ids
        stage_parents = dict[int, set[int]]()  # stage_id -> set of parent stage_ids

        logger.debug("Building stage dependencies...")
        # Initialize all stage dependencies
        for stage_id in self.stage_train_datas.keys():
            self.stage_dependencies[stage_id] = []
            stage_children[stage_id] = set()
            stage_parents[stage_id] = set()

        # Iterate through all stages to find dependencies
        for stage_id, stage_data in self.stage_train_datas.items():
            # Get input stages of current stage
            op_input_stages = stage_data.submit_ops.op_input_stages
            # logger.debug(f"_build_stage_dependencies op_input_stages [op => stage_id] {op_input_stages}")

            # Fix: convert string to integer
            input_stages = set()
            for input_stage_str in op_input_stages.values():
                try:
                    input_stage_id = int(input_stage_str)
                    input_stages.add(input_stage_id)
                except (ValueError, TypeError):
                    logger.warning(f"Invalid input stage ID: {input_stage_str} for stage {stage_id}")
                    continue

            # logger.debug(f"Stage {stage_id} input stages: {input_stages}")

            for input_stage_id in input_stages:
                if input_stage_id in self.stage_train_datas:
                    # input_stage_id is a dependency of current stage
                    self.stage_dependencies[stage_id].append(self.stage_train_datas[input_stage_id])
                    # Establish parent-child relationship
                    stage_parents[stage_id].add(input_stage_id)
                    stage_children[input_stage_id].add(stage_id)
                    # logger.debug(f"Stage {stage_id} depends on stage {input_stage_id}")
                else:
                    logger.warning(f"Input stage {input_stage_id} not found in stage_train_data for stage {stage_id}")

        # logger.debug(f"stage_dependencies = {[(sid, len(deps)) for sid, deps in self.stage_dependencies.items()]}")

        # Use topological sort to calculate depth
        # Find all stages without parent nodes (root nodes)
        root_stages = [stage_id for stage_id, parents in stage_parents.items() if len(parents) == 0]

        if not root_stages:
            logger.warning("No root stages found, there might be circular dependencies")
            # If no root nodes, set all nodes to depth 1
            for stage_id in self.stage_train_datas.keys():
                self.stage_depth[stage_id] = 1
            self.max_depth = 1
            self.stage_topology = list(self.stage_train_datas.keys())
            return

        # Use queue for topological sort and depth calculation
        from collections import deque

        queue = deque()
        in_degree = {stage_id: len(parents) for stage_id, parents in stage_parents.items()}

        # Initialize root nodes with depth 1 (topmost depth is 1 as required)
        for root_stage in root_stages:
            queue.append(root_stage)
            self.stage_depth[root_stage] = 1

        self.max_depth = 1
        processed_stages = []

        # Topological sort and calculate depth
        while queue:
            current_stage = queue.popleft()
            processed_stages.append(current_stage)
            current_depth = self.stage_depth[current_stage]
            self.max_depth = max(self.max_depth, current_depth)

            # Process all child stages
            for child_stage in stage_children[current_stage]:
                # Decrease child stage's in-degree
                in_degree[child_stage] -= 1

                # Update child stage's depth
                child_depth = current_depth + 1
                if child_stage in self.stage_depth:
                    self.stage_depth[child_stage] = max(self.stage_depth[child_stage], child_depth)
                else:
                    self.stage_depth[child_stage] = child_depth

                # If all dependencies of child stage are processed, add to queue
                if in_degree[child_stage] == 0:
                    queue.append(child_stage)

        # Check for circular dependencies or unprocessed nodes
        if len(processed_stages) != len(self.stage_train_datas):
            remaining_stages = set(self.stage_train_datas.keys()) - set(processed_stages)
            logger.warning(f"Some stages not processed, possibly due to circular dependency: {remaining_stages}")
            # Set default depth for remaining stages
            for stage_id in remaining_stages:
                if stage_id not in self.stage_depth:
                    self.stage_depth[stage_id] = self.max_depth + 1
                    self.max_depth = self.stage_depth[stage_id]

        # Build topological sort sequence (sorted by depth from small to large)
        self.stage_topology = sorted(self.stage_train_datas.keys(), key=lambda x: self.stage_depth.get(x, 0))

    def gen_op_card_stat_dataset(self, output_path: Path, op_card_feature_builder: OpCardFeatureBuilder):
        logger.info(f"Generating op card(stat) dataset to {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = OpCardFeature.get_feature_colnames() + ["output_rows"]
            writer.writerow(col_names)

            # Generate op_card_dataset
            for stage_id, stage_train_data in self.stage_train_datas.items():
                submit_ops = stage_train_data.submit_ops
                success_ops = stage_train_data.success_ops
                all_submit_ops_sub_tree = submit_ops.get_all_sub_trees()
                for op_id, op in submit_ops.op_dict.items():
                    if op_id not in all_submit_ops_sub_tree:
                        logger.warning(f"Operator {op_id} not found in submit ops sub tree for stage {stage_id}")
                        continue
                    logger.debug(
                        f"--------------Processing submit operator {op_id} in stage {stage_id}------------------"
                    )
                    op_card_feature = op_card_feature_builder.build_feature(
                        stage_operator=op,
                        sub_tree_plan=all_submit_ops_sub_tree[op_id],
                    )
                    writer.writerow(op_card_feature.encode().tolist() + [op.predict_output_rows])

                all_success_ops_sub_tree = success_ops.get_all_sub_trees()
                for op_id, op in success_ops.op_dict.items():
                    logger.debug(f"Processing success operator {op_id} in stage {stage_id}")
                    if op_id not in all_success_ops_sub_tree:
                        logger.warning(f"Operator {op_id} not found in success ops sub tree for stage {stage_id}")
                        continue
                    logger.debug(
                        f"--------------Processing success operator {op_id} in stage {stage_id}------------------"
                    )
                    op_card_feature = op_card_feature_builder.build_feature(
                        stage_operator=op,
                        sub_tree_plan=all_success_ops_sub_tree[op_id],
                    )
                    writer.writerow(op_card_feature.encode().tolist() + [op.predict_output_rows])
            return

    def _qerror_exceed_threshold(self, real: float, predict: float, threshold: float = 100.0) -> bool:
        if real <= 0 or predict <= 0:
            logger.warning(f"Real or predict value is non-positive: real={real}, predict={predict}")
            return True
        qerror = max(real / predict, predict / real)
        return qerror > threshold

    def update_op_card_predict(
        self,
        update_stage_id: int,
        predict_submit_ops: dict[int, StageOperators],
        predict_success_ops: dict[int, StageOperators],
        op_card_feature_builder,
        op_card_model,
    ):
        topology_index = self.stage_topology.index(update_stage_id)
        for stage_id in self.stage_topology[topology_index:]:
            op_input_stages = predict_submit_ops[stage_id].op_input_stages
            input_stage_to_op = {input_stage: op_id for op_id, input_stage in op_input_stages.items()}

            # Get latest prediction of dependent stage, update input operator's metrics
            for dep_stage in self.stage_dependencies.get(stage_id, []):
                dep_stage_id = dep_stage.stage_id
                update_op_id = input_stage_to_op.get(dep_stage.stage_id, None)
                if update_op_id is None:
                    raise ValueError(f"Update operator ID not found for stage {dep_stage.stage_id}")

                if stage_id == update_stage_id:
                    dep_real_metrics = self.stage_train_datas[dep_stage_id].success_ops.get_stage_metrics()
                    dep_real_metrics.operator_id = update_op_id
                    predict_submit_ops[stage_id].update_op_metrics(update_op_id, dep_real_metrics)
                    predict_success_ops[stage_id].update_op_metrics(update_op_id, dep_real_metrics)
                else:
                    dep_predict_metrics = predict_success_ops[dep_stage_id].get_stage_metrics()
                    dep_predict_metrics.operator_id = update_op_id
                    predict_submit_ops[stage_id].update_op_metrics(update_op_id, dep_predict_metrics)
                    predict_success_ops[stage_id].update_op_metrics(update_op_id, dep_predict_metrics)

            predict_submit_ops[stage_id].update_op_card_predict(op_card_feature_builder, op_card_model)
            predict_success_ops[stage_id].update_op_card_predict(op_card_feature_builder, op_card_model)

    def gen_op_card_dataset(
        self,
        output_path: Path,
        op_card_feature_builder: OpCardFeatureBuilder,
        op_card_model: Optional[OpCardModel],
        feedback: bool = False,
    ):
        logger.info(f"Generating op card dataset to {output_path}")
        if op_card_model is None:
            raise ValueError("op_card_model must be provided to generate op card dataset")

        predict_submit_ops = dict[int, StageOperators]()
        predict_success_ops = dict[int, StageOperators]()

        for stage_id in self.stage_topology:
            submit_ops = copy.deepcopy(self.stage_train_datas[stage_id].submit_ops)
            success_ops = copy.deepcopy(self.stage_train_datas[stage_id].success_ops)
            predict_submit_ops[stage_id] = submit_ops
            predict_success_ops[stage_id] = success_ops

        # Initial prediction
        self.update_op_card_predict(1, predict_submit_ops, predict_success_ops, op_card_feature_builder, op_card_model)

        if feedback:
            # Check if dependency predictions deviate too much, if so update
            for stage_id in self.stage_topology:
                submit_ops = self.stage_train_datas[stage_id].submit_ops
                success_ops = self.stage_train_datas[stage_id].success_ops
                op_input_stages = submit_ops.op_input_stages
                input_stage_to_op = {input_stage: op_id for op_id, input_stage in op_input_stages.items()}

                # Get real cardinality of dependent stage, update input operator's metrics
                qerror_exceed = False
                for dep_stage in self.stage_dependencies[stage_id]:
                    dep_stage_id = dep_stage.stage_id
                    dep_predict_metrics = predict_success_ops[dep_stage_id].get_stage_metrics()
                    dep_real_metrics = success_ops.get_stage_metrics()

                    qerror_exceed = qerror_exceed or self._qerror_exceed_threshold(
                        real=dep_real_metrics.output_rows,
                        predict=dep_predict_metrics.output_rows,
                    )
                    if dep_predict_metrics.output_rows <= 0 or dep_real_metrics.output_rows <= 0:
                        logger.warning(
                            f"Stage {stage_id} dependency stage {dep_stage.stage_id} has non-positive output rows, skipping qerror check"
                        )
                    if qerror_exceed:
                        break

                if qerror_exceed:
                    logger.info(
                        f"Stage {stage_id} dependency stage {dep_stage.stage_id} predict {dep_predict_metrics} deviates from real {dep_real_metrics}, updating..."
                    )
                    update_op_id = input_stage_to_op.get(dep_stage.stage_id, None)
                    if update_op_id is None:
                        raise ValueError(f"Update operator ID not found for stage {dep_stage.stage_id}")
                    self.update_op_card_predict(
                        stage_id, predict_submit_ops, predict_success_ops, op_card_feature_builder, op_card_model
                    )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = OpCardFeature.get_feature_colnames() + ["output_rows"]
            writer.writerow(col_names)

            # Generate op_card_dataset
            for stage_id in self.stage_topology:
                submit_ops = predict_submit_ops[stage_id]
                success_ops = predict_success_ops[stage_id]
                all_submit_ops_sub_tree = submit_ops.get_all_sub_trees()
                for op_id, op in submit_ops.op_dict.items():
                    if op_id not in all_submit_ops_sub_tree:
                        logger.warning(f"Operator {op_id} not found in submit ops sub tree for stage {stage_id}")
                        continue

                    op_card_feature = op_card_feature_builder.build_feature(
                        stage_operator=op,
                        sub_tree_plan=all_submit_ops_sub_tree[op_id],
                    )
                    writer.writerow(op_card_feature.encode().tolist() + [op.predict_output_rows])

                all_success_ops_sub_tree = success_ops.get_all_sub_trees()
                for op_id, op in success_ops.op_dict.items():
                    logger.debug(f"Processing success operator {op_id} in stage {stage_id}")
                    if op_id not in all_success_ops_sub_tree:
                        logger.warning(f"Operator {op_id} not found in success ops sub tree for stage {stage_id}")
                        continue

                    op_card_feature = op_card_feature_builder.build_feature(
                        stage_operator=op,
                        sub_tree_plan=all_success_ops_sub_tree[op_id],
                    )
                    writer.writerow(op_card_feature.encode().tolist() + [op.predict_output_rows])

    def gen_stage_runtime_stat_dataset(
        self,
        output_path: Path,
        stage_runtime_feature_builder: StageRuntimeFeatureBuilder,
    ):
        logger.info(f"Generating stage runtime(stat) dataset to {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = StageRuntimeFeature.get_feature_colnames() + ["stage_runtime"]
            writer.writerow(col_names)

            for stage_id, stage_train_data in self.stage_train_datas.items():
                submit_ops = stage_train_data.submit_ops
                success_ops = stage_train_data.success_ops
                stage_data = self.stage_train_datas[stage_id]
                submit_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                    stage_ops=submit_ops,
                    stage_resource=stage_data.resource,
                )
                writer.writerow(submit_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])
                success_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                    stage_ops=success_ops,
                    stage_resource=stage_data.resource,
                )
                writer.writerow(success_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])
            return

    def gen_stage_runtime_dataset(
        self,
        output_path: Path,
        stage_runtime_feature_builder: StageRuntimeFeatureBuilder,
        op_card_feature_builder: Optional[OpCardFeatureBuilder],
        op_card_model: Optional[OpCardModel],
        feedback: bool = False,
    ):
        if op_card_feature_builder is None or op_card_model is None:
            raise ValueError(
                "op_card_feature_builder and op_card_model must be provided to generate stage runtime dataset"
            )

        predict_submit_ops = dict[int, StageOperators]()
        predict_success_ops = dict[int, StageOperators]()

        for stage_id in self.stage_topology:
            submit_ops = copy.deepcopy(self.stage_train_datas[stage_id].submit_ops)
            success_ops = copy.deepcopy(self.stage_train_datas[stage_id].success_ops)
            predict_submit_ops[stage_id] = submit_ops
            predict_success_ops[stage_id] = success_ops

        # Initial prediction
        self.update_op_card_predict(1, predict_submit_ops, predict_success_ops, op_card_feature_builder, op_card_model)

        if feedback:
            # Check if dependency predictions deviate too much, if so update
            for stage_id in self.stage_topology:
                submit_ops = self.stage_train_datas[stage_id].submit_ops
                success_ops = self.stage_train_datas[stage_id].success_ops
                op_input_stages = submit_ops.op_input_stages
                input_stage_to_op = {input_stage: op_id for op_id, input_stage in op_input_stages.items()}

                # Get real cardinality of dependent stage, update input operator's metrics
                qerror_exceed = False
                for dep_stage in self.stage_dependencies[stage_id]:
                    dep_stage_id = dep_stage.stage_id
                    dep_predict_metrics = predict_success_ops[dep_stage_id].get_stage_metrics()
                    dep_real_metrics = success_ops.get_stage_metrics()

                    qerror_exceed = qerror_exceed or self._qerror_exceed_threshold(
                        real=dep_real_metrics.output_rows,
                        predict=dep_predict_metrics.output_rows,
                    )
                    if dep_predict_metrics.output_rows <= 0 or dep_real_metrics.output_rows <= 0:
                        logger.warning(
                            f"Stage {stage_id} dependency stage {dep_stage.stage_id} has non-positive output rows, skipping qerror check"
                        )
                    if qerror_exceed:
                        break

                if qerror_exceed:
                    logger.info(
                        f"Stage {stage_id} dependency stage {dep_stage.stage_id} predict {dep_predict_metrics} deviates from real {dep_real_metrics}, updating..."
                    )
                    update_op_id = input_stage_to_op.get(dep_stage.stage_id, None)
                    if update_op_id is None:
                        raise ValueError(f"Update operator ID not found for stage {dep_stage.stage_id}")
                    self.update_op_card_predict(
                        stage_id, predict_submit_ops, predict_success_ops, op_card_feature_builder, op_card_model
                    )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = StageRuntimeFeature.get_feature_colnames() + ["stage_runtime"]
            writer.writerow(col_names)

            for stage_id in self.stage_topology:
                submit_ops = predict_submit_ops[stage_id]
                success_ops = predict_success_ops[stage_id]
                stage_data = self.stage_train_datas[stage_id]
                submit_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                    stage_ops=submit_ops,
                    stage_resource=stage_data.resource,
                )
                writer.writerow(submit_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])
                success_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                    stage_ops=success_ops,
                    stage_resource=stage_data.resource,
                )
                writer.writerow(success_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])


# Global function for multiprocessing
def _process_job_chunk_op_card(
    job_chunk: list[tuple[str, JobTrainData]], op_card_feature_builder: OpCardFeatureBuilder
) -> list[list]:
    """Process a batch of jobs' op card data"""
    result_rows = []

    for job_name, job_train_data in job_chunk:
        for stage_id, stage_train_data in job_train_data.stage_train_datas.items():
            submit_ops = stage_train_data.submit_ops
            success_ops = stage_train_data.success_ops

            # Process submit_ops
            all_submit_ops_sub_tree = submit_ops.get_all_sub_trees()
            for op_id, op in submit_ops.op_dict.items():
                if op_id not in all_submit_ops_sub_tree:
                    logger.warning(f"Operator {op_id} not found in submit ops sub tree for stage {stage_id}")
                    continue

                op_card_feature = op_card_feature_builder.build_feature(
                    stage_operator=op,
                    sub_tree_plan=all_submit_ops_sub_tree[op_id],
                )
                result_rows.append(op_card_feature.encode().tolist() + [op.predict_output_rows])

            # Process success_ops
            all_success_ops_sub_tree = success_ops.get_all_sub_trees()
            for op_id, op in success_ops.op_dict.items():
                if op_id not in all_success_ops_sub_tree:
                    logger.warning(f"Operator {op_id} not found in success ops sub tree for stage {stage_id}")
                    continue

                op_card_feature = op_card_feature_builder.build_feature(
                    stage_operator=op,
                    sub_tree_plan=all_success_ops_sub_tree[op_id],
                )
                result_rows.append(op_card_feature.encode().tolist() + [op.predict_output_rows])

    return result_rows


def _process_job_chunk_stage_runtime(
    job_chunk: list[tuple[str, JobTrainData]], stage_runtime_feature_builder: StageRuntimeFeatureBuilder
) -> list[list]:
    """Process a batch of jobs' stage runtime data"""
    result_rows = []

    for job_name, job_train_data in job_chunk:
        for stage_id, stage_train_data in job_train_data.stage_train_datas.items():
            submit_ops = stage_train_data.submit_ops
            success_ops = stage_train_data.success_ops
            stage_data = job_train_data.stage_train_datas[stage_id]

            # Process submit_ops
            submit_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                stage_ops=submit_ops,
                stage_resource=stage_data.resource,
            )
            result_rows.append(submit_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])

            # Process success_ops
            success_stage_runtime_feature = stage_runtime_feature_builder.build_feature(
                stage_ops=success_ops,
                stage_resource=stage_data.resource,
            )
            result_rows.append(success_stage_runtime_feature.encode().tolist() + [stage_data.stage_runtime])

    return result_rows


def _process_job_stage_runtime_all_depths(
    job_item: tuple[str, JobTrainData],
    output_dir: Path,
    stage_feature_builder: StageRuntimeFeatureBuilder,
    op_card_feature_builder: Optional[OpCardFeatureBuilder],
    op_card_model: Optional[OpCardModel],
    feedback: bool = False,
) -> str:
    """Process all depths of stage runtime data for a single job"""
    job_name, job_train_data = job_item
    op_card_dataset_dir = output_dir / "with_feedback" if feedback else output_dir / "without_feedback"
    op_card_dataset_dir.mkdir(parents=True, exist_ok=True)
    output_path = op_card_dataset_dir / f"{job_name}.csv"
    job_train_data.gen_stage_runtime_dataset(
        output_path, stage_feature_builder, op_card_feature_builder, op_card_model, feedback=feedback
    )

    return job_name


class TrainDataParser:
    def __init__(self, root_dir: Path):
        self.root_path = root_dir
        self.jobs_train_data: dict[str, JobTrainData] = {}

    def list_jobs(self) -> list[Path]:
        """List all job folder paths"""
        return [p for p in self.root_path.iterdir() if p.is_dir()]

    def parse_all_jobs(self) -> Self:
        """Parse all job data"""
        for job_path in tqdm(self.list_jobs(), desc="Parsing jobs"):
            if not job_path.is_dir():
                continue
            job_name = job_path.name
            try:
                self.jobs_train_data[job_name] = self.parse_job_data(job_path)
            except Exception as e:
                print(f"Error parsing job {job_name}: {e}")
        return self

    def parse_job_data(self, job_path: Path) -> JobTrainData:
        stage_metrics_dir = job_path / "stage_metrics"
        submit_plan_dir = job_path / "submit_plan"
        success_plan_dir = job_path / "success_plan"
        stage_runtime_csv = job_path / "success_graph_data.csv"

        if not stage_metrics_dir.exists():
            raise FileNotFoundError(f"Stage metrics directory not found: {stage_metrics_dir}")
        if not submit_plan_dir.exists():
            raise FileNotFoundError(f"Submit graph directory not found: {submit_plan_dir}")
        if not stage_runtime_csv.exists():
            raise FileNotFoundError(f"Stage runtime CSV file not found: {stage_runtime_csv}")

        stage_runtime_data = self._parse_stage_runtime(stage_runtime_csv)

        stage_train_datas = dict[int, StageTrainData]()
        stage_resource = self._parse_stage_resource(job_path.name)

        # Parse each stage's data
        for metrics_file in stage_metrics_dir.glob("stage*_metrics.csv"):
            stage_name = metrics_file.stem.replace("_metrics", "")
            submit_plan_file = submit_plan_dir / f"{stage_name}_plan.csv"
            success_plan_file = success_plan_dir / f"{stage_name}_plan.csv"
            stage_id = self._safe_int(stage_name.replace("stage", ""))

            submit_stage_ops, success_stage_ops = self._parse_stage_files(
                submit_plan_file, success_plan_file, metrics_file
            )
            stage_train_datas[stage_id] = StageTrainData(
                stage_id=stage_id,
                submit_ops=submit_stage_ops,
                success_ops=success_stage_ops,
                resource=stage_resource,
                stage_runtime=stage_runtime_data.get(stage_id, 0.0),
            )

            logger.debug(f"Parsed Stage {stage_id}: {stage_train_datas[stage_id].submit_ops}")
        return JobTrainData(
            stage_train_datas=stage_train_datas,
        )

    def _parse_stage_files(
        self, submit_plan_file: Path, success_plan_file: Path, metrics_file: Path
    ) -> tuple[StageOperators, StageOperators]:
        """Parse single stage's CSV files"""
        submit_stage_ops = dict[int, StageOperator]()
        success_stage_ops = dict[int, StageOperator]()
        logger.debug(
            f"Parsing submit file: {submit_plan_file}, success file: {success_plan_file}, metrics file: {metrics_file}"
        )
        with (
            open(submit_plan_file, "r") as submit_csv_file,
            open(success_plan_file, "r") as success_csv_file,
            open(metrics_file, "r") as metrics_csv_file,
        ):
            submit_csv_reader = csv.DictReader(submit_csv_file)
            success_csv_reader = csv.DictReader(success_csv_file)
            metrics_csv_reader = csv.DictReader(metrics_csv_file)

            last_op_type = None
            last_op_output_rows = None
            for submit_row, success_row, metrics_row in zip(submit_csv_reader, success_csv_reader, metrics_csv_reader):
                submit_stage_operator = self._parse_plan_csv_row(submit_row)
                success_stage_operator = self._parse_plan_csv_row(success_row)

                op_id = submit_stage_operator.current_op_id
                operator_metric = self._parse_metrics_csv_row(op_id, metrics_row)

                # Special handling for ShuffleReaderExec because original metric doesn't track
                replace_op_type = ["CoalesceBatchesExec", "CoalescePartitionsExec", "SortPreservingMergeExec"]
                if success_stage_operator.operator_type == "ShuffleReaderExec":
                    if last_op_type in replace_op_type:
                        if last_op_output_rows:
                            operator_metric.output_rows = last_op_output_rows
                            logger.debug(f"Set ShuffleReaderExec output_rows = {last_op_output_rows}")
                        else:
                            logger.warning(
                                f"Last operator output rows is None for operator {op_id}, using 0 as default."
                            )
                    else:
                        logger.warning(f"Last operator type is not in {replace_op_type}, but {last_op_type}")

                submit_stage_operator.update_metrics(operator_metric)
                success_stage_operator.update_metrics(operator_metric)

                submit_stage_ops[op_id] = submit_stage_operator
                success_stage_ops[op_id] = success_stage_operator

                last_op_type = submit_stage_operator.operator_type
                last_op_output_rows = submit_stage_operator.predict_output_rows

        logger.debug(
            f"Parsed {len(submit_stage_ops)} submit operators and {len(success_stage_ops)} success operators for stage."
        )
        return StageOperators(submit_stage_ops), StageOperators(success_stage_ops)

    def _parse_plan_csv_row(self, row) -> StageOperator:
        # Create basic field dictionary
        fields: dict[str, int | str | None | bool | float] = {}

        exclude_fields = [
            "job_id",
            "job_name",
            "output_links",
        ]

        # Process integer fields
        int_fields = [
            "stage_id",
            "current_op_id",
            "parent_op_id",
            "coalesce_batch_target_batch_size",
            "global_limit_skip",
            "local_limit_fetch",
            "memory_partitions",
            "lazy_memory_partitions",
            "repartition_input_partitions",
            "partial_sort_common_prefix_length",
            "streaming_table_partition_sizes",
            "memory_table_partitions",
            "shuffle_reader_partitions",
        ]

        # Process precision type fields
        precision_fields = [
            "stat_num_rows",
            "stat_total_byte_size",
        ]

        # Process boolean fields
        bool_fields = [
            "preserve_partitioning",
            "recursive_query_is_distinct",
            "repartition_preserve_order",
            "streaming_table_infinite_source",
        ]

        # Fields that could be None
        none_fields = [
            "topk_fetch",
            "agg_limit",
            "coalesce_batch_fetch",
            "global_limit_fetch",
            "repartition_sort_exprs",
            "partial_sort_tok_fetch",
            "sort_preserving_merge_fetch",
            "streaming_table_fetch",
            "shuffle_read_stage_id",
        ]

        for key, value in row.items():
            if key in exclude_fields:
                continue
            # Handle empty values
            if not value or value == "":
                fields[key] = "" if key not in none_fields else None
                continue

            # Convert based on field type
            if key in int_fields and value not in ["None", "null"]:
                fields[key] = self._safe_int(value)
            elif key in precision_fields:
                exact, precision_value = self._parse_precision(value)
                match key:
                    case "stat_num_rows":
                        fields["stat_num_rows_exact"] = exact
                        fields["stat_num_rows"] = precision_value
                    case "stat_total_byte_size":
                        fields["stat_total_byte_size_exact"] = exact
                        fields["stat_total_byte_size"] = precision_value
                    case _:
                        raise ValueError(f"Unknown precision field: {key}")
            elif key in bool_fields:
                fields[key] = value.lower() == "true"
            elif key in none_fields and value.lower() in ["none", "null"]:
                fields[key] = None
            else:
                fields[key] = value

        # TODO: predict data
        # TODO: Compare and check validation
        return StageOperator(**fields)  # type: ignore

    def _parse_precision(self, precision_str: str) -> tuple[float, float]:
        """Parse precision string"""
        precision_type = precision_str.split("(")[0].strip()
        match precision_type:
            case "Absent":
                return 0.0, 0.0
            case "Exact":
                value = float(precision_str.split("(")[1].split(")")[0])
                return 1.0, value
            case "Inexact":
                value = float(precision_str.split("(")[1].split(")")[0])
                return 0.5, value
            case _:
                raise ValueError(f"Unknown precision type: {precision_type}")

    def _safe_int(self, value: str, default=0):
        if not value or value.strip() == "":
            return default
        try:
            return int(value)
        except ValueError:
            logger.warning(f"Invalid integer value '{value}', using default {default}")
            return default

    def _parse_metrics_csv_row(self, op_id: int, row) -> OperatorMetric:
        return OperatorMetric(
            operator_id=op_id,
            output_rows=self._safe_int(row.get("output_rows", "0")),
        )

    def _parse_stage_resource(self, job_name: str) -> StageResource:
        # Extract VM spec: content after _T up to next _
        vm_spec_match = re.search(r"_T([^_]+)", job_name)
        vm_spec_name = vm_spec_match.group(1) if vm_spec_match else "unknown"
        if vm_spec_name == "unknown":
            raise ValueError(f"Cannot extract VM spec from job name '{job_name}'")

        vm_spec_idx = get_idx_by_vm_type_name(vm_spec_name)

        # Extract VM count: digits after _C
        vm_count_match = re.search(r"_C(\d+)", job_name)
        vm_count = int(vm_count_match.group(1)) if vm_count_match else 1

        return StageResource(
            vm_spec_idx=vm_spec_idx,
            vm_count=vm_count,
            vm_spec_name=vm_spec_name,
        )

    def _parse_stage_runtime(self, stage_runtime_csv: Path) -> dict[int, float]:
        """Parse success_graph_data.csv, return {stage_id: runtime_ms}"""
        stage_times = {}
        with open(stage_runtime_csv, "r") as file:
            for row in csv.DictReader(file):
                try:
                    sid = int(row["stage_id"])
                    sched = int(row["task_scheduled_time"])
                    finish = int(row["task_finish_time"])
                    if sid not in stage_times:
                        stage_times[sid] = [sched, finish]
                    else:
                        stage_times[sid][0] = min(stage_times[sid][0], sched)
                        stage_times[sid][1] = max(stage_times[sid][1], finish)
                except Exception:
                    continue
        return {sid: finish - sched for sid, (sched, finish) in stage_times.items()}

    def _extract_sf_query_key(self, job_name: str) -> tuple[str, str]:
        """Extract SF and Query ID from job name
        Example: TPCH_SF10_P16_Tecs.c8i.large_C1-10_Q12-20250911_222311 -> ('10', '12')
        """
        import re

        # Extract SF number
        sf_match = re.search(r"SF(\d+)", job_name)
        sf = sf_match.group(1) if sf_match else "unknown"

        # Extract Query ID
        query_match = re.search(r"Q(\d+)", job_name)
        query_id = query_match.group(1) if query_match else "unknown"

        return (sf, query_id)

    def gen_stage_runtime_dataset(
        self,
        output_dir: Path,
        stage_feature_builder: StageRuntimeFeatureBuilder,
        op_card_feature_builder: Optional[OpCardFeatureBuilder],
        op_card_model: Optional[OpCardModel],
        for_train: bool,
        feedback: bool,
        num_processes: Optional[int] = None,
    ):
        if self.jobs_train_data is None:
            logger.debug("No jobs data parsed yet, parsing all jobs now.")
            self.parse_all_jobs()

        if for_train:
            self.gen_stage_runtime_dataset_for_train(output_dir / "stage_runtime_training.csv", stage_feature_builder)
            return

        if num_processes is None:
            num_processes = min(cpu_count(), len(self.jobs_train_data))

        output_dir.mkdir(parents=True, exist_ok=True)

        # Prepare job data
        job_items = list(self.jobs_train_data.items())

        with Pool(processes=num_processes) as pool:
            # Create partial function, fix other parameters
            process_func = partial(
                _process_job_stage_runtime_all_depths,
                output_dir=output_dir,
                stage_feature_builder=stage_feature_builder,
                op_card_feature_builder=op_card_feature_builder,
                op_card_model=op_card_model,
                feedback=feedback,
            )

            # Process all jobs in parallel
            results = list(tqdm(pool.imap(process_func, job_items), total=len(job_items), desc="Processing jobs"))

        logger.info(
            f"Dataset written to {output_dir} successfully using {num_processes} processes. Processed {len(results)} jobs."
        )

    def gen_op_card_dataset(
        self,
        output_dir: Path,
        op_card_feature_builder: OpCardFeatureBuilder,
        op_card_model: Optional[OpCardModel],
        for_train: bool,
        feedback: bool,
    ):
        if self.jobs_train_data is None:
            logger.debug("No jobs data parsed yet, parsing all jobs now.")
            self.parse_all_jobs()

        if for_train:
            self.gen_op_card_dataset_for_train(output_dir / "op_card_training.csv", op_card_feature_builder)
            return

        # Track processed SF + Query ID combinations
        processed_queries = set()

        # Write all data
        for job_name, job_train_data in tqdm(self.jobs_train_data.items(), desc="Writing dataset"):
            # Extract SF and Query ID
            sf_query_key = self._extract_sf_query_key(job_name)
            # Check if same SF + Query combination has been processed
            if sf_query_key in processed_queries:
                continue
            op_card_dataset_dir = output_dir / "with_feedback" if feedback else output_dir / "without_feedback"
            op_card_dataset_dir.mkdir(parents=True, exist_ok=True)
            output_path = op_card_dataset_dir / f"{job_name}.csv"
            job_train_data.gen_op_card_dataset(output_path, op_card_feature_builder, op_card_model, feedback=feedback)

            processed_queries.add(sf_query_key)
            logger.info(f"Processed SF{sf_query_key[0]} Q{sf_query_key[1]} for the first time")

        logger.info(f"Dataset generation completed. Processed {len(processed_queries)} unique SF+Query combinations.")

    def gen_op_card_dataset_for_train(
        self,
        output_path: Path,
        op_card_feature_builder: OpCardFeatureBuilder,
        num_processes: Optional[int] = None,
    ):
        if num_processes is None:
            num_processes = min(cpu_count(), len(self.jobs_train_data))

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Split work into multiple processes
        job_items = list(self.jobs_train_data.items())
        chunk_size = max(1, len(job_items) // num_processes)

        with Pool(processes=num_processes) as pool:
            # Create partial function, fix op_card_feature_builder parameter
            process_func = partial(_process_job_chunk_op_card, op_card_feature_builder=op_card_feature_builder)

            # Split tasks and process in parallel
            chunks = [job_items[i : i + chunk_size] for i in range(0, len(job_items), chunk_size)]
            results = pool.map(process_func, chunks)

        # Merge results to output file
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = OpCardFeature.get_feature_colnames() + ["output_rows"]
            writer.writerow(col_names)

            # Write results from all processes
            for result_rows in results:
                writer.writerows(result_rows)

        logger.info(f"Op card dataset written to {output_path} successfully using {num_processes} processes.")

    def gen_stage_runtime_dataset_for_train(
        self,
        output_path: Path,
        stage_runtime_feature_builder: StageRuntimeFeatureBuilder,
        num_processes: Optional[int] = None,
    ):
        if num_processes is None:
            num_processes = min(cpu_count(), len(self.jobs_train_data))

        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Split work into multiple processes
        job_items = list(self.jobs_train_data.items())
        chunk_size = max(1, len(job_items) // num_processes)

        with Pool(processes=num_processes) as pool:
            # Create partial function, fix stage_runtime_feature_builder parameter
            process_func = partial(
                _process_job_chunk_stage_runtime, stage_runtime_feature_builder=stage_runtime_feature_builder
            )

            # Split tasks and process in parallel
            chunks = [job_items[i : i + chunk_size] for i in range(0, len(job_items), chunk_size)]
            results = pool.map(process_func, chunks)

        # Merge results to output file
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            # Write header
            col_names = StageRuntimeFeature.get_feature_colnames() + ["stage_runtime"]
            writer.writerow(col_names)

            # Write results from all processes
            for result_rows in results:
                writer.writerows(result_rows)

        logger.info(f"Stage runtime dataset written to {output_path} successfully using {num_processes} processes.")

    def gen_word2vec_dataset(self, output_path: Path):
        if self.jobs_train_data is None:
            logger.debug("No jobs data parsed yet, parsing all jobs now.")
            self.parse_all_jobs()

        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.debug(f"Writing tokenizer dataset to {output_path}")
        with open(output_path, "w", newline="") as f:
            # Write all data
            for job_train_data in tqdm(self.jobs_train_data.values(), desc="Writing tokenizer dataset"):
                for stage_data in job_train_data.stage_train_datas.values():
                    for op in stage_data.submit_ops.op_dict.values():
                        filtered_op_str = self._filter_empty_fields(str(op))
                        field_values = self._extract_field_values(filtered_op_str)
                        for value in field_values:
                            f.write(f"{value}\n")
                    for op in stage_data.success_ops.op_dict.values():
                        filtered_op_str = self._filter_empty_fields(str(op))
                        field_values = self._extract_field_values(filtered_op_str)
                        for value in field_values:
                            f.write(f"{value}\n")

        logger.info(f"Tokenizer dataset written to {output_path} successfully.")

    def _filter_empty_fields(self, op_str: str) -> str:
        """Filter out empty value fields"""
        import re

        # Remove fields like key='' or key=""
        return re.sub(r'\w+=([\'"][\'"]|None)(, )?', "", op_str).replace("(, ", "(").replace(", )", ")")

    def _extract_field_values(self, op_str: str) -> list[str]:
        """Extract field values"""
        import re

        # Match key=value pattern, value could be string (with quotes) or number/boolean
        pattern = r'\w+=([\'"][^\'"]*[\'"]|[^,\)]+)'
        matches = re.findall(pattern, op_str)

        # Clean values, remove quotes
        values = []
        for match in matches:
            value = match.strip()
            # Remove quotes from string
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            elif value.startswith("'") and value.endswith("'"):
                value = value[1:-1]
            # Only keep non-empty values
            if value:
                values.append(value)

        return values
