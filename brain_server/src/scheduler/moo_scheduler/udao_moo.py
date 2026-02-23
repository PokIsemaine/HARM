import json
from pathlib import Path
import time
from common.bs_config import BSConfig
from common.job_info import JobInfo
from common.recommend_policy import RecommendPolicy
from predict_model.feature_util.feature_builder import OpCardFeatureBuilder
from predict_model.models.card_model import OpCardModel
from predict_model.predict import JobPredictResult, PredictModel
from scheduler.common.job_state import ScheduleJobState
from scheduler.common.stage_resource import StageResource
from server_resource.vm_type import VMType
import torch as th
import numpy as np
from typing import Optional
from udao.optimization.concepts.utils import InputVariables, InputParameters
from udao.optimization.concepts import Objective, IntegerVariable
from udao.optimization.concepts.problem import MOProblem
from udao.optimization.moo.progressive_frontier import SequentialProgressiveFrontier, ParallelProgressiveFrontier
from udao.optimization.soo.mogd import MOGD
from loguru import logger

PredictResults = dict[str, JobPredictResult]()


class VMResourceAllocationProblemUDAO:
    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        vm_types: list[VMType],
        vm_types_idx: dict[str, int],
        old_job_state: Optional[ScheduleJobState] = None,
    ):
        self.config = config
        self.job_info = job_info
        self.num_stages = job_info.get_num_stages()  # Get number of stages
        self.vm_types = vm_types
        self.vm_types_idx = vm_types_idx
        self.old_recommend_resource = old_job_state.recommend_resource if old_job_state else None
        self.old_stage_predict_execution_time = old_job_state.stage_predict_execution_time if old_job_state else None
        self.request_timestamp = old_job_state.request_timestamp if old_job_state else None
        self.name_to_moo_idx = {vm_type.name: idx for idx, vm_type in enumerate(vm_types)}

        moo_eval_dir = self.config.run_data_dir / "moo_eval" / f"{job_info.job_record_name}_{job_info.job_id}"
        Path(moo_eval_dir).mkdir(parents=True, exist_ok=True)
        self.log_file = (
            moo_eval_dir / f"eval_log_udao_{job_info.job_record_name}_{job_info.job_id}_{int(time.time())}.jsonl"
        )
        self.evaluation_counter = 0

        PredictResults.clear()

        if self.config.model_dir is None or not Path(self.config.model_dir).exists():
            raise ValueError("Model directory is not configured or does not exist, cannot perform resource recommendation.")
        if not self.config.enable_mock_predict and self.config.model_dir:
            self.word2vec_model_path = self.config.model_dir / "word2vec.model"
            self.tokenizer_path = self.config.model_dir / "word2vec_tokenizer.json"
            self.op_card_feature_builder = OpCardFeatureBuilder(self.word2vec_model_path, self.tokenizer_path)
            self.op_card_model_path = self.config.model_dir / "op_card.onnx"
            self.op_card_model = OpCardModel().load_onnx_model(self.op_card_model_path)
            if self.config.stage_level_recommendation:
                for stage_id in self.job_info.stage_topological_order:
                    if self.job_info.is_success_stage(stage_id) or (not self.job_info.stage_can_run(stage_id)):
                        continue
                    self.job_info.update_stage_op_card_predict(
                        stage_id=stage_id,
                        op_card_feature_builder=self.op_card_feature_builder,
                        op_card_model=self.op_card_model,
                    )
            else:
                self.job_info.update_op_card_predict(self.op_card_feature_builder, self.op_card_model)
        self.predict_model = PredictModel(config)

        self.problem = self.create_udao_moo_problem()
        self.so_solver = MOGD(
            MOGD.Params(
                learning_rate=1e-3,
                max_iters=250,
                max_time=1000,  # ms
                patience=10,
                multistart=1,
                objective_stress=2,
            )
        )
        # ParallelProgressiveFrontier is very slow because it needs to load the model each time (onnx cannot be pickled), cannot complete within acceptable time
        # self.mo_solver = ParallelProgressiveFrontier(
        #     solver=self.so_solver,
        #     params=ParallelProgressiveFrontier.Params(processes=10, max_iters=10),
        # )
        self.mo_solver = SequentialProgressiveFrontier(
            solver=self.so_solver,
            params=SequentialProgressiveFrontier.Params(),
        )

    def _evaluate_query_cost(
        self,
        input_variables: InputVariables,
        input_parameters: InputParameters = None,
    ) -> th.Tensor:
        """
        Calculate the cost for the given resource configuration (implemented within class, alternative to CostObjectiveFunction)
        """
        costs = []

        # Get the number of samples for the first variable and convert to numpy
        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {}
            for k, v in input_variables.items():
                if isinstance(v, th.Tensor):
                    input_vars_np[k] = v.detach().cpu().numpy()
                else:
                    input_vars_np[k] = np.array(v) if not isinstance(v, np.ndarray) else v
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        # Calculate cost for each sample
        for i in range(batch_size):
            recommend_resource = {}
            solution_id_parts = []
            for stage_id in range(1, self.num_stages + 1):
                vm_count_key = f"vm_count_stage_{stage_id}"
                vm_spec_key = f"vm_spec_stage_{stage_id}"

                vm_count = int(input_vars_np[vm_count_key][i])
                moo_vm_spec_idx = int(input_vars_np[vm_spec_key][i])
                vm_spec_name = self.vm_types[moo_vm_spec_idx].name
                vm_spec_idx = self.vm_types_idx[vm_spec_name]
                solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

                recommend_resource[stage_id] = StageResource(
                    vm_count=vm_count,
                    vm_spec_idx=vm_spec_idx,
                    vm_spec_name=vm_spec_name,
                )

            job_state = ScheduleJobState(
                config=self.config,
                job_id=self.job_info.job_id,
                job_info=self.job_info,
                recommend_resource=recommend_resource,
            )
            job_state.request_timestamp = self.request_timestamp
            if self.old_stage_predict_execution_time:
                job_state.stage_predict_execution_time = self.old_stage_predict_execution_time

            predict_result = self.predict_model.predict(job_state)
            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            PredictResults[solution_id] = predict_result
            costs.append(float(predict_result.job_predict_cost))
            self._log_evaluation(
                recommend_resource=recommend_resource,
                cost=predict_result.job_predict_cost,
                time_ms=predict_result.job_predict_time_ms,
                tier="udao_stage" if self.config.stage_level_recommendation else "udao_query",
            )
        return th.tensor(costs, dtype=th.float32, requires_grad=True)

    def _evaluate_query_runtime(
        self,
        input_variables: InputVariables,
        input_parameters: InputParameters = None,
    ) -> th.Tensor:
        """
        Calculate execution time for the given resource configuration (implemented within class, alternative to RuntimeObjectiveFunction)
        """
        execution_times = []

        # Get the number of samples for the first variable and convert to numpy
        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {}
            for k, v in input_variables.items():
                if isinstance(v, th.Tensor):
                    input_vars_np[k] = v.detach().cpu().numpy()
                else:
                    input_vars_np[k] = np.array(v) if not isinstance(v, np.ndarray) else v
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        # Calculate execution time for each sample
        for i in range(batch_size):
            recommend_resource = {}
            solution_id_parts = []
            for stage_id in range(1, self.num_stages + 1):
                vm_count_key = f"vm_count_stage_{stage_id}"
                vm_spec_key = f"vm_spec_stage_{stage_id}"

                vm_count = int(input_vars_np[vm_count_key][i])
                moo_vm_spec_idx = int(input_vars_np[vm_spec_key][i])
                vm_spec_name = self.vm_types[moo_vm_spec_idx].name
                vm_spec_idx = self.vm_types_idx[vm_spec_name]
                solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

                recommend_resource[stage_id] = StageResource(
                    vm_count=vm_count,
                    vm_spec_idx=vm_spec_idx,
                    vm_spec_name=vm_spec_name,
                )

            job_state = ScheduleJobState(
                config=self.config,
                job_id=self.job_info.job_id,
                job_info=self.job_info,
                recommend_resource=recommend_resource,
            )
            job_state.request_timestamp = self.request_timestamp
            if self.old_stage_predict_execution_time:
                job_state.stage_predict_execution_time = self.old_stage_predict_execution_time

            predict_result = self.predict_model.predict(job_state)
            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            PredictResults[solution_id] = predict_result
            execution_times.append(float(predict_result.job_predict_time_ms))

        return th.tensor(execution_times, dtype=th.float32, requires_grad=True)

    def _log_evaluation(
        self,
        recommend_resource: dict[int, StageResource],
        cost: float,
        time_ms: float,
        tier: str = "udao_query",
    ):
        """Log UDAO evaluation results to JSONL file"""
        if not self.log_file:
            return
        log_entry: dict = {
            "timestamp": time.time(),
            "job_id": self.job_info.job_id,
            "evaluation_counter": self.evaluation_counter,
            "tier": tier,
            "configuration": {"stages": {}},
            "predictions": {"cost": float(cost), "time_ms": float(time_ms)},
        }
        for stage_id, stage_resource in recommend_resource.items():
            log_entry["configuration"]["stages"][stage_id] = {
                "vm_count": int(stage_resource.vm_count),
                "vm_spec_idx": int(stage_resource.vm_spec_idx),
                "vm_spec_name": stage_resource.vm_spec_name,
            }
        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write UDAO evaluation log: {e}")
        finally:
            self.evaluation_counter += 1

    # Usage example
    def create_udao_moo_problem(self) -> MOProblem:
        """Create UDAO multi-objective optimization problem"""

        # Create objective functions
        def cost_objective_func(input_variables: InputVariables, input_parameters: InputParameters = None) -> th.Tensor:
            return self._evaluate_query_cost(input_variables, input_parameters)

        def runtime_objective_func(
            input_variables: InputVariables, input_parameters: InputParameters = None
        ) -> th.Tensor:
            return self._evaluate_query_runtime(input_variables, input_parameters)

        # Define objectives
        cost_objective = Objective(
            name="cost",
            minimize=True,  # Minimize cost
            function=cost_objective_func,
            lower=0,
            upper=float("inf"),
        )

        runtime_objective = Objective(
            name="runtime",
            minimize=True,  # Minimize execution time
            function=runtime_objective_func,
            lower=0,
            upper=float("inf"),
        )

        # Define decision variables
        variables = dict[str, IntegerVariable]()
        num_stages = self.job_info.get_num_stages()

        for stage_id in range(1, num_stages + 1):
            if self.config.stage_level_recommendation and not self.job_info.stage_can_run(stage_id):
                # Fix variables, simulate not recommended
                variables[f"vm_count_stage_{stage_id}"] = IntegerVariable(
                    lower=0,
                    upper=0,
                )
                variables[f"vm_spec_stage_{stage_id}"] = IntegerVariable(
                    lower=0,
                    upper=0,
                )
                continue

            if (
                self.job_info.is_success_stage(stage_id)
                and self.old_recommend_resource
                and stage_id in self.old_recommend_resource
            ):
                old_stage_resource = self.old_recommend_resource.get(stage_id, None)
                if old_stage_resource is None:
                    raise ValueError(f"Old recommended resource for stage {stage_id} not found.")
                # Fix variables
                variables[f"vm_count_stage_{stage_id}"] = IntegerVariable(
                    lower=old_stage_resource.vm_count,
                    upper=old_stage_resource.vm_count,
                )
                old_moo_vm_type_idx = self.name_to_moo_idx.get(old_stage_resource.vm_spec_name, None)
                if old_moo_vm_type_idx is None:
                    raise ValueError(f"Old VMType {old_stage_resource.vm_spec_name} not found in current vm_types.")
                variables[f"vm_spec_stage_{stage_id}"] = IntegerVariable(
                    lower=old_moo_vm_type_idx,
                    upper=old_moo_vm_type_idx,
                )
                continue

            lower_bound = 1
            upper_bound = min(self.config.max_vm_count, self.job_info.stages[stage_id].stage_partitions)
            if self.config.wun_weight and self.config.importance_choice:
                cost_weight = self.config.wun_weight[0]
                time_weight = self.config.wun_weight[1]
                max_adjust = max(1, self.job_info.stages[stage_id].stage_partitions // 2)  # Maximum adjustment range, can be tuned
                bias = time_weight - cost_weight  # ∈ [-1, 1], positive: biased toward time, negative: biased toward cost

                if cost_weight > time_weight:
                    # Biased toward cost: reduce upper bound
                    delta = int(round(max_adjust * (-bias)))  # (-bias) because bias is negative
                    upper_bound = max(lower_bound, upper_bound - delta)

                elif time_weight > cost_weight:
                    # Biased toward performance: raise lower bound
                    delta = int(round(max_adjust * bias))
                    lower_bound = min(upper_bound, lower_bound + delta)
                logger.debug(
                    f"Stage {self.stage_id} WUN={self.config.wun_weight} VM Count variable range adjusted: [{lower_bound}, {upper_bound}]"
                )

            variables[f"vm_count_stage_{stage_id}"] = IntegerVariable(
                lower=lower_bound,
                upper=upper_bound,
            )

            # Actually an enumerated variable, taking values as indices of vm_types
            variables[f"vm_spec_stage_{stage_id}"] = IntegerVariable(
                lower=0,
                upper=len(self.vm_types) - 1,
            )

        # Create multi-objective optimization problem
        moo_problem = MOProblem(
            objectives=[cost_objective, runtime_objective],
            variables=variables,
            constraints=[],  # No constraints
        )

        return moo_problem

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        start_time = time.time()
        moo_result = self.mo_solver.solve(self.problem)
        dt1 = time.time() - start_time
        logger.info(f"MOO solve time: {dt1:.2f} seconds")
        return moo_result

    def result_to_policies(self, moo_result: tuple[np.ndarray, np.ndarray]) -> list[RecommendPolicy]:
        policies = []
        moo_objs, moo_vars = moo_result
        cost_objs, runtime_objs = moo_objs[:, 0], moo_objs[:, 1]
        for i in range(len(moo_vars)):
            solution_vars = moo_vars[i]

            # Extract vm_counts and vm_specs_idx from dictionary
            vm_counts = dict[int, int]()
            vm_specs_idx = dict[int, int]()
            vm_specs_name = dict[int, str]()
            solution_id_parts = []

            for stage_id in range(1, self.num_stages + 1):
                vm_count = int(solution_vars[f"vm_count_stage_{stage_id}"])
                moo_vm_spec_idx = int(solution_vars[f"vm_spec_stage_{stage_id}"])
                vm_spec_name = self.vm_types[moo_vm_spec_idx].name
                vm_spec_idx = self.vm_types_idx[vm_spec_name]

                vm_counts[stage_id] = vm_count
                vm_specs_idx[stage_id] = vm_spec_idx
                vm_specs_name[stage_id] = vm_spec_name
                solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            predict_result = PredictResults.get(solution_id, None)
            if predict_result is None:
                raise ValueError(f"Predict result for solution_id {solution_id} not found.")

            policy = RecommendPolicy(
                vm_counts=vm_counts,
                vm_specs_idx=vm_specs_idx,
                vm_specs_name=vm_specs_name,
                stage_predict_execution_time=predict_result.stage_predict_execution_time,
                stage_predict_start_times=predict_result.stage_predict_start_times,
                job_cost=float(cost_objs[i]),
                job_execution_time=int(runtime_objs[i]),
            )
            policies.append(policy)

        return policies

    def choose_best_policy(self, moo_result: tuple[np.ndarray, np.ndarray]) -> RecommendPolicy:
        """
        Auto Selection: Elbow method to select optimal policy (UDAO version)
        """
        moo_objs, moo_vars = moo_result

        best_idx = (
            self._find_elbow_solution(moo_objs)
            if self.config.best_policy == "elbow"
            else self._find_wun_solution(moo_objs, wun_weight=self.config.wun_weight)
        )

        # Extract solution from dictionary
        solution_vars = moo_vars[best_idx]

        vm_counts = dict[int, int]()
        vm_specs_idx = dict[int, int]()
        vm_specs_name = dict[int, str]()

        solution_id_parts = []
        for stage_id in range(1, self.num_stages + 1):
            vm_count = int(solution_vars[f"vm_count_stage_{stage_id}"])
            moo_vm_spec_idx = int(solution_vars[f"vm_spec_stage_{stage_id}"])
            vm_spec_name = self.vm_types[moo_vm_spec_idx].name
            vm_spec_idx = self.vm_types_idx[vm_spec_name]

            vm_specs_name[stage_id] = vm_spec_name
            vm_counts[stage_id] = vm_count
            vm_specs_idx[stage_id] = vm_spec_idx
            solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

        solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
        predict_result = PredictResults.get(solution_id, None)
        if predict_result is None:
            raise ValueError(f"Predict result for solution_id {solution_id} not found.")
        # Extract cost and execution time from objective function values
        job_cost, job_execution_time = moo_objs[best_idx]

        return RecommendPolicy(
            vm_counts=vm_counts,
            vm_specs_idx=vm_specs_idx,
            vm_specs_name=vm_specs_name,
            stage_predict_execution_time=predict_result.stage_predict_execution_time,
            stage_predict_start_times=predict_result.stage_predict_start_times,
            job_cost=job_cost,
            job_execution_time=job_execution_time,
        )

    def _find_wun_solution(self, F: np.ndarray, wun_weight=None) -> int:
        """Use WUN strategy to select optimal solution"""
        if F is None or len(F) == 0:
            raise ValueError("Pareto front is empty, cannot select solution")

        if wun_weight is None:
            wun_weight = np.array([0.5, 0.5])
        logger.info(f"WUN weights: cost={wun_weight[0]:.2f}, time={wun_weight[1]:.2f}")

        f_utopia = np.min(F, axis=0)
        f_range = np.max(F, axis=0) - np.min(F, axis=0)
        f_range = np.where(f_range < 1e-8, 1.0, f_range)
        F_normalized = (F - f_utopia) / f_range

        weighted_distances = np.sqrt(np.sum(wun_weight * F_normalized**2, axis=1))
        best_idx = np.argmin(weighted_distances)

        logger.info(
            f"WUN selected solution #{best_idx}: "
            f"cost={F[best_idx][0]:.5f}, time={F[best_idx][1]:.5f}ms, "
            f"weighted_distance={weighted_distances[best_idx]:.5f}"
        )

        return int(best_idx)

    def _find_elbow_solution(self, F: np.ndarray) -> int:
        """
        Use elbow method to find optimal solution (UDAO version)

        Parameters
        ----------
        F : np.ndarray
            Objective function value array with shape (n_solutions, n_objectives)
            F[:, 0] is the cost value, F[:, 1] is the execution time value

        Returns
        -------
        int
            Index of the optimal solution
        """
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

        # Calculate perpendicular distance from each point to the line between endpoints
        def point_line_distance(point, line_start, line_end):
            if np.allclose(line_start, line_end):
                return np.linalg.norm(point - line_start)
            return np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)

        distances = np.array([point_line_distance(pt, p1, p2) for pt in points])
        return int(np.argmax(distances))
