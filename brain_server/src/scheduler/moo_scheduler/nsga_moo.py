import json
from pathlib import Path
import time
from typing import Optional
from venv import logger
import numpy as np
from pymoo.core.problem import Problem
from common.bs_config import BSConfig
from common.job_info import JobInfo
from common.recommend_policy import RecommendPolicy
from predict_model.feature_util.feature_builder import OpCardFeatureBuilder
from predict_model.models.card_model import OpCardModel
from scheduler.common.job_state import ScheduleJobState
from scheduler.common.stage_resource import StageResource
from predict_model.predict import JobPredictResult, PredictModel
from server_resource.vm_type import VMType
from pymoo.algorithms.moo.nsga3 import NSGA3  # type: ignore
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.termination import get_termination


class VMResourceAllocationProblem(Problem):
    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        vm_types: list[VMType],
        vm_types_idx: dict[str, int],
        old_recommend_resource: Optional[dict[int, StageResource]] = None,
        old_stage_predict_execution_time: Optional[dict[int, float]] = None,
    ):
        self.config = config
        self.job_info = job_info
        self.vm_types = vm_types
        self.vm_types_idx = vm_types_idx
        self.old_recommend_resource = old_recommend_resource
        self.old_stage_predict_execution_time = old_stage_predict_execution_time
        self.name_to_moo_idx = {vm_type.name: idx for idx, vm_type in enumerate(vm_types)}
        self.evaluation_counter = 0

        moo_eval_dir = self.config.run_data_dir / "moo_eval" / f"{job_info.job_record_name}_{job_info.job_id}"
        Path(moo_eval_dir).mkdir(parents=True, exist_ok=True)
        self.log_file = (
            moo_eval_dir / f"eval_log_nsag3_{job_info.job_record_name}_{job_info.job_id}_{int(time.time())}.jsonl"
        )

        if not self.config.enable_mock_predict and self.config.model_dir:
            self.word2vec_model_path = self.config.model_dir / "word2vec.model"
            self.tokenizer_path = self.config.model_dir / "word2vec_tokenizer.json"
            self.op_card_feature_builder = OpCardFeatureBuilder(self.word2vec_model_path, self.tokenizer_path)
            self.op_card_model_path = self.config.model_dir / "op_card.onnx"
            self.op_card_model = OpCardModel().load_onnx_model(self.op_card_model_path)
            self.job_info.update_op_card_predict(self.op_card_feature_builder, self.op_card_model)

        self.num_stages = job_info.get_num_stages()  # Get number of stages
        if self.config.model_dir is None or not Path(self.config.model_dir).exists():
            raise ValueError("Model directory is not configured or does not exist, cannot proceed with resource recommendation.")
        self.predict_model = PredictModel(config)

        n_var = 2 * self.num_stages
        n_obj = 2  # Now there are two objectives: cost and execution time
        n_constr = 0  # No constraints

        # Lower and upper bounds [VM count, VM configuration index]
        xl = np.array([1, 0] * self.num_stages)
        xu = np.array([8, len(vm_types) - 1] * self.num_stages)

        for stage_id, stage in self.job_info.stages.items():
            vm_count_idx = (stage_id - 1) * 2
            vm_spec_idx = vm_count_idx + 1
            xu[vm_count_idx] = min(xu[vm_count_idx], stage.stage_partitions)
            if (
                self.job_info.is_success_stage(stage_id)
                and old_recommend_resource
                and stage_id in old_recommend_resource
            ):
                old_stage_resource = old_recommend_resource.get(stage_id, None)
                if old_stage_resource is None:
                    raise ValueError(f"Old recommended resource for stage {stage_id} not found.")
                xl[vm_count_idx] = old_stage_resource.vm_count
                xu[vm_count_idx] = old_stage_resource.vm_count
                old_moo_vm_type_idx = self.name_to_moo_idx.get(old_stage_resource.vm_spec_name, None)
                if old_moo_vm_type_idx is None:
                    raise ValueError(f"Old VMType {old_stage_resource.vm_spec_name} not found in current vm_types.")
                xl[vm_spec_idx] = old_moo_vm_type_idx
                xu[vm_spec_idx] = old_moo_vm_type_idx

        self.predict_result = dict[str, JobPredictResult]()
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, xl=xl, xu=xu)

    def _log_evaluation(self, vm_counts: list[int], moo_vm_specs_idx: list[int], cost, time_ms, tier="tier2"):
        """Log evaluation results to JSONL file"""
        if not self.log_file:
            return

        log_entry: dict = {
            "timestamp": time.time(),
            "job_id": self.job_info.job_id,
            "evaluation_id": self.evaluation_counter,
            "configuration": {"stages": {}},
            "predictions": {"cost": float(cost), "time_ms": float(time_ms)},
        }

        # Record each stage's configuration
        for stage_idx in range(self.num_stages):
            stage_id = stage_idx + 1
            vm_spec_name = self.vm_types[moo_vm_specs_idx[stage_idx]].name
            vm_spec_idx = self.vm_types_idx.get(vm_spec_name, None)
            if vm_spec_idx is None:
                raise ValueError(f"VMType {vm_spec_name} not found in vm_types_idx.")
            log_entry["configuration"]["stages"][stage_id] = {
                "vm_count": int(vm_counts[stage_idx]),
                "vm_spec_idx": int(vm_spec_idx),
                "vm_spec_name": vm_spec_name,
            }

        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write evaluation log: {e}")

    def _evaluate(self, x, out, *args, **kwargs):
        """
        x.shape = (pop_size, num_stages * 2)
        pop_size: Number of solutions
        num_stages: Number of stages, each stage's resource allocation consists of two parts: VM count and VM configuration index.
        TODO:
        1. Parallel optimization: https://pymoo.org/problems/parallelization.html
        2. Cython acceleration
        """
        vm_counts, moo_vm_specs_idx = x[:, ::2].astype(int), x[:, 1::2].astype(int)
        estimate_costs, estimate_times = np.zeros(x.shape[0]), np.zeros(x.shape[0])
        for i in range(x.shape[0]):
            vm_specs_name = [self.vm_types[moo_vm_spec_idx].name for moo_vm_spec_idx in moo_vm_specs_idx[i]]
            vm_specs_idx = [self.vm_types_idx[name] for name in vm_specs_name]

            job_state = ScheduleJobState(
                config=self.config,
                job_id=self.job_info.job_id,
                job_info=self.job_info,
                recommend_resource={
                    stage_id_idx + 1: StageResource(
                        vm_count=vm_counts[i][stage_id_idx],
                        vm_spec_idx=vm_specs_idx[stage_id_idx],
                        vm_spec_name=vm_specs_name[stage_id_idx],
                    )
                    for stage_id_idx in range(self.num_stages)
                },
            )
            if self.old_stage_predict_execution_time:
                job_state.stage_predict_execution_time = self.old_stage_predict_execution_time
            predict_result = self.predict_model.predict(job_state)
            estimate_costs[i] = predict_result.job_predict_cost
            estimate_times[i] = predict_result.job_predict_time_ms

            # Generate unique id
            solution_id = f"{self.job_info.job_id}" + "_".join(
                [f"{vm_counts[i][stage_idx]}-{vm_specs_idx[stage_idx]}" for stage_idx in range(self.num_stages)]
            )
            self.predict_result[solution_id] = predict_result

            # Record evaluation results
            self._log_evaluation(vm_counts[i], moo_vm_specs_idx[i], estimate_costs[i], estimate_times[i])
            self.evaluation_counter += 1

        out["F"] = np.column_stack([estimate_costs, estimate_times])

    def solve(self):
        pop_size = self.job_info.get_num_stages() * len(self.vm_types) // 2
        ref_dirs = get_reference_directions("das-dennis", 2, n_partitions=6)
        algorithm = NSGA3(
            pop_size=pop_size,
            ref_dirs=ref_dirs,
            sampling=IntegerRandomSampling(),
        )
        termination = get_termination("time", "00:00:03")
        moo_result = minimize(
            self,
            algorithm,
            termination,
            verbose=True,
            save_history=False,
        )
        return moo_result

    def result_to_policies(self, moo_result) -> list[RecommendPolicy]:
        """Convert results to recommended policy list"""
        policies = []
        for i in range(moo_result.X.shape[0]):
            solution = moo_result.X[i]
            # stage_id (starts from 1) = stage_idx + 1
            vm_counts = {stage_idx + 1: count for stage_idx, count in enumerate(solution[::2].astype(int))}
            moo_vm_specs_idx = solution[1::2].astype(int)
            vm_specs_name = {stage_idx + 1: self.vm_types[idx].name for stage_idx, idx in enumerate(moo_vm_specs_idx)}
            vm_specs_idx = {stage_idx + 1: self.vm_types_idx[name] for stage_idx, name in vm_specs_name.items()}
            cost, execution_time = moo_result.F[i]
            solution_id = f"{self.job_info.job_id}" + "_".join(
                [f"{vm_counts[stage_idx + 1]}-{vm_specs_idx[stage_idx + 1]}" for stage_idx in range(self.num_stages)]
            )
            predict_result = self.predict_result.get(solution_id, None)
            if not predict_result:
                raise ValueError(f"Predict result not found for solution_id: {solution_id}")
            policies.append(
                RecommendPolicy(
                    vm_counts=vm_counts,
                    vm_specs_idx=vm_specs_idx,
                    vm_specs_name=vm_specs_name,
                    stage_predict_execution_time=predict_result.stage_predict_execution_time,
                    stage_predict_start_times=predict_result.stage_predict_start_times,
                    job_cost=cost,
                    job_execution_time=int(execution_time),
                )
            )
        return policies

    def choose_best_policy(self, moo_result) -> RecommendPolicy:
        """Select best strategy - using elbow method"""
        # TODO: WUN strategy
        elbow_idx = self._find_elbow_solution(moo_result.F)
        solution = moo_result.X[elbow_idx]
        # stage_id (starts from 1) = stage_idx + 1
        vm_counts = {stage_idx + 1: count for stage_idx, count in enumerate(solution[::2].astype(int))}
        moo_vm_specs_idx = solution[1::2].astype(int)
        vm_specs_name = {stage_idx + 1: self.vm_types[idx].name for stage_idx, idx in enumerate(moo_vm_specs_idx)}
        vm_specs_idx = {stage_idx + 1: self.vm_types_idx[name] for stage_idx, name in vm_specs_name.items()}
        cost, execution_time = moo_result.F[elbow_idx]
        solution_id = f"{self.job_info.job_id}" + "_".join(
            [f"{vm_counts[stage_idx + 1]}-{vm_specs_idx[stage_idx + 1]}" for stage_idx in range(self.num_stages)]
        )

        predict_result = self.predict_result.get(solution_id, None)
        if not predict_result:
            raise ValueError(f"Predict result not found for solution_id: {solution_id}")

        best_policy = RecommendPolicy(
            vm_counts=vm_counts,
            vm_specs_idx=vm_specs_idx,
            vm_specs_name=vm_specs_name,
            stage_predict_execution_time=predict_result.stage_predict_execution_time,
            stage_predict_start_times=predict_result.stage_predict_start_times,
            job_cost=cost,
            job_execution_time=int(execution_time),
        )

        return best_policy

    def _find_elbow_solution(self, F):
        """
        Find optimal solution using elbow method
        """
        import numpy as np

        costs = F[:, 0]
        times = F[:, 1]

        # Normalize
        norm_costs = (costs - costs.min()) / (costs.max() - costs.min() + 1e-8)
        norm_times = (times - times.min()) / (times.max() - times.min() + 1e-8)
        points = np.stack([norm_costs, norm_times], axis=1)

        # Endpoints: lowest cost, lowest time
        idx_cost_min = np.argmin(norm_costs)
        idx_time_min = np.argmin(norm_times)
        p1 = points[idx_cost_min]
        p2 = points[idx_time_min]

        # Calculate vertical distance from each point to the line connecting endpoints
        def point_line_distance(point, line_start, line_end):
            if np.allclose(line_start, line_end):
                return np.linalg.norm(point - line_start)
            return np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)

        distances = np.array([point_line_distance(pt, p1, p2) for pt in points])
        return np.argmax(distances)
