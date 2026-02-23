import json
from pathlib import Path
import time
import numpy as np
from typing import Optional
from multiprocessing import Pool, cpu_count
from loguru import logger

from common.bs_config import BSConfig
from common.job_info import JobInfo
from common.recommend_policy import RecommendPolicy
from predict_model.feature_util.feature_builder import OpCardFeatureBuilder
from predict_model.model_manager import get_model_manager

from predict_model.predict import JobPredictResult, PredictModel
from resource_manager.ecs_manager import ECSManager
from scheduler.common.job_state import ScheduleJobState
from scheduler.common.stage_resource import StageResource
from server_resource.vm_type import VMType

import torch as th
from udao.optimization.concepts.utils import InputVariables, InputParameters
from udao.optimization.concepts import Objective, IntegerVariable
from udao.optimization.concepts.problem import MOProblem
from udao.optimization.moo.progressive_frontier import SequentialProgressiveFrontier
from udao.optimization.soo.mogd import MOGD


class StageOptimizationSubProblem:
    """First-level subproblem: Multi-objective optimization for a single Stage"""

    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        stage_id: int,
        vm_types: list[VMType],
        vm_types_idx: dict[str, int],
        old_stage_resource: Optional[StageResource] = None,
        old_stage_predict_execution_time: Optional[float] = None,
        log_file: Optional[str] = None,
        only_init_stage: bool = False,
        shared_pool_mostly_ecs_type: Optional[str] = None,
    ):
        self.config = config
        self.job_info = job_info
        self.job_id = job_info.job_id
        self.stage_id = stage_id
        self.stage_info = job_info.stages[stage_id]
        self.vm_types = vm_types
        self.vm_types_idx = vm_types_idx
        self.name_to_moo_idx = {vm_type.name: idx for idx, vm_type in enumerate(vm_types)}
        self.only_init_stage = only_init_stage
        self.shared_pool_mostly_ecs_type = shared_pool_mostly_ecs_type

        self.old_stage_resource = old_stage_resource
        self.old_stage_predict_execution_time = old_stage_predict_execution_time
        self.log_file = log_file
        self.evaluation_counter = 0

        if self.config.model_dir is None or not Path(self.config.model_dir).exists():
            raise ValueError("Model directory is not configured or does not exist, cannot proceed with resource recommendation.")
        self.predict_model = PredictModel(config)

        self.predict_cache: dict[str, float] = {}

        # Create UDAO problem
        self.problem = self._create_udao_problem()

        # Configure solver
        self.so_solver = MOGD(
            MOGD.Params(
                learning_rate=1e-3,
                max_iters=50,
                max_time=500,  # ms
                patience=5,
                multistart=1,
                objective_stress=2,
            )
        )

        self.mo_solver = SequentialProgressiveFrontier(
            solver=self.so_solver,
            params=SequentialProgressiveFrontier.Params(),
        )

    def _create_udao_problem(self) -> MOProblem:
        """Create UDAO multi-objective optimization problem"""

        # Stage-level cost objective function
        def stage_cost_objective_func(
            input_variables: InputVariables,
            input_parameters: InputParameters = None,
        ) -> th.Tensor:
            return self._evaluate_stage_cost(input_variables)

        # Stage-level time objective function
        def stage_runtime_objective_func(
            input_variables: InputVariables,
            input_parameters: InputParameters = None,
        ) -> th.Tensor:
            return self._evaluate_stage_runtime(input_variables)

        # Define objectives
        cost_objective = Objective(
            name="cost",
            minimize=True,
            function=stage_cost_objective_func,
            lower=0,
            upper=float("inf"),
        )

        runtime_objective = Objective(
            name="runtime",
            minimize=True,
            function=stage_runtime_objective_func,
            lower=0,
            upper=float("inf"),
        )

        # Define decision variables
        variables = {}
        stage = self.job_info.stages[self.stage_id]

        lower_bound = 1
        upper_bound = min(self.config.max_vm_count, stage.stage_partitions)

        if self.config.wun_weight and self.config.importance_choice:
            cost_weight = self.config.wun_weight[0]
            time_weight = self.config.wun_weight[1]
            max_adjust = max(1, stage.stage_partitions // 2)  # Adjustment amplitude upper limit, adjustable
            bias = time_weight - cost_weight  # ∈ [-1, 1], positive: biased towards time, negative: biased towards cost

            if cost_weight > time_weight:
                # Biased towards cost: reduce upper bound
                delta = int(round(max_adjust * (-bias)))  # (-bias) because bias is negative
                upper_bound = max(lower_bound, upper_bound - delta)

            elif time_weight > cost_weight:
                # Biased towards performance: increase lower bound
                delta = int(round(max_adjust * bias))
                lower_bound = min(upper_bound, lower_bound + delta)
            logger.debug(
                f"Stage {self.stage_id} WUN={self.config.wun_weight} VM Count variable range adjusted: [{lower_bound}, {upper_bound}]"
            )

        variables[f"vm_spec_stage_{self.stage_id}"] = IntegerVariable(lower=0, upper=len(self.vm_types) - 1)
        if self.only_init_stage and self.job_info.is_leaf_stage(self.stage_id):
            if self.shared_pool_mostly_ecs_type:
                vm_spec_number = self.name_to_moo_idx.get(self.shared_pool_mostly_ecs_type, None)
                if vm_spec_number is None:
                    raise ValueError(
                        f"{self.shared_pool_mostly_ecs_type} VM type not found in available VM types, cannot set default VM type for initial stage."
                    )
                logger.info(
                    f"init stage preferentially selects shared pool common VM type {self.shared_pool_mostly_ecs_type} corresponding index: {vm_spec_number}"
                )
            else:
                vm_spec_number = self.name_to_moo_idx.get("ecs.c8i.large", None)
                if vm_spec_number is None:
                    raise ValueError("ecs.c8i.large VM type not found in available VM types, cannot set default VM type for initial stage.")
                logger.info(f"init stage preferentially selects shared pool common VM type ecs.c8i.large corresponding index: {vm_spec_number}")
            variables[f"vm_spec_stage_{self.stage_id}"] = IntegerVariable(lower=vm_spec_number, upper=vm_spec_number)
        variables[f"vm_count_stage_{self.stage_id}"] = IntegerVariable(lower=lower_bound, upper=upper_bound)

        return MOProblem(
            objectives=[cost_objective, runtime_objective],
            variables=variables,
            constraints=[],
        )

    def _log_evaluation(
        self,
        vm_count: int,
        vm_spec_idx: int,
        vm_spec_name: str,
        cost: float,
        time_ms: float,
        tier="tier1_stage",
    ):
        """Log Stage level evaluation results to JSONL file"""
        if not self.log_file:
            return

        log_entry = {
            "timestamp": time.time(),
            "job_id": self.job_id,
            "stage_id": self.stage_id,
            "tier": tier,
            "evaluation_id": self.evaluation_counter,
            "configuration": {
                "vm_count": int(vm_count),
                "vm_spec_idx": int(vm_spec_idx),
                "vm_spec_name": vm_spec_name,
            },
            "predictions": {
                "cost": float(cost),
                "time_ms": float(time_ms),
            },
        }

        try:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write Stage {self.stage_id} evaluation log: {e}")

    def _evaluate_stage_cost(self, input_variables: InputVariables) -> th.Tensor:
        """Evaluate Stage level cost"""
        costs = []

        # Process input data
        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {
                k: v.detach().cpu().numpy() if isinstance(v, th.Tensor) else np.array(v)
                for k, v in input_variables.items()
            }
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        # Calculate cost for each sample
        for i in range(batch_size):
            vm_count = int(input_vars_np[f"vm_count_stage_{self.stage_id}"][i])
            moo_vm_spec_idx = int(input_vars_np[f"vm_spec_stage_{self.stage_id}"][i])
            vm_spec_name = self.vm_types[moo_vm_spec_idx].name
            vm_spec_idx = self.vm_types_idx[vm_spec_name]
            stage_resource = StageResource(vm_count=vm_count, vm_spec_idx=vm_spec_idx, vm_spec_name=vm_spec_name)

            predict_id = f"{self.job_id}_stage{self.stage_id}_{vm_count}-{vm_spec_idx}"
            if predict_id in self.predict_cache:
                stage_predict_execution_time = self.predict_cache[predict_id]
            else:
                stage_predict_execution_time = self.predict_model.stage_predict(self.stage_info, stage_resource)

                self.predict_cache[predict_id] = stage_predict_execution_time
            stage_predict_cost = (
                stage_predict_execution_time / 1000 * vm_count * self.vm_types[moo_vm_spec_idx].price_per_hour / 3600.0
            )
            costs.append(float(stage_predict_cost))
            self._log_evaluation(vm_count, vm_spec_idx, vm_spec_name, stage_predict_cost, stage_predict_execution_time)
            self.evaluation_counter += 1
        return th.tensor(costs, dtype=th.float32, requires_grad=True)

    def _evaluate_stage_runtime(self, input_variables: InputVariables) -> th.Tensor:
        """Evaluate Stage level runtime"""
        execution_times = []

        # Process input data
        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {
                k: v.detach().cpu().numpy() if isinstance(v, th.Tensor) else np.array(v)
                for k, v in input_variables.items()
            }
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        # Calculate execution time for each sample
        for i in range(batch_size):
            vm_count = int(input_vars_np[f"vm_count_stage_{self.stage_id}"][i])
            moo_vm_spec_idx = int(input_vars_np[f"vm_spec_stage_{self.stage_id}"][i])
            vm_spec_name = self.vm_types[moo_vm_spec_idx].name
            vm_spec_idx = self.vm_types_idx[vm_spec_name]
            stage_resource = StageResource(vm_count=vm_count, vm_spec_idx=vm_spec_idx, vm_spec_name=vm_spec_name)

            predict_id = f"{self.job_id}_stage{self.stage_id}_{vm_count}-{vm_spec_idx}"
            if predict_id in self.predict_cache:
                stage_predict_execution_time = self.predict_cache[predict_id]
            else:
                stage_predict_execution_time = self.predict_model.stage_predict(self.stage_info, stage_resource)
                self.predict_cache[predict_id] = stage_predict_execution_time

            execution_times.append(float(stage_predict_execution_time))

        return th.tensor(execution_times, dtype=th.float32, requires_grad=True)

    def solve(self) -> dict:
        """Solve optimization problem"""
        logger.info(f"Start solving optimization problem for Stage {self.stage_id} (UDAO)")
        start_time = time.time()

        try:
            if (
                self.job_info.is_success_stage(self.stage_id)
                or self.stage_id in self.job_info.scheduled_stages
                or (
                    (not self.only_init_stage)
                    and self.job_info.is_leaf_stage(self.stage_id)
                    and self.config.enable_async_recommend
                )
            ):
                logger.info(f"Stage {self.stage_id} succeeded/scheduled, using historical resources as the only solution")
                if self.old_stage_resource is None or self.old_stage_predict_execution_time is None:
                    raise ValueError("Stage succeeded but missing historical resource or execution time, cannot use old resource.")
                vm_spec_name = self.old_stage_resource.vm_spec_name
                vm_count = self.old_stage_resource.vm_count
                vm_spec_idx = self.old_stage_resource.vm_spec_idx
                moo_vm_spec_idx = self.name_to_moo_idx[vm_spec_name]
                stage_predict_execution_time = self.old_stage_predict_execution_time
                stage_predict_cost = (
                    stage_predict_execution_time
                    / 1000
                    * vm_count
                    * self.vm_types[moo_vm_spec_idx].price_per_hour
                    / 3600.0
                )

                return {
                    "stage_id": self.stage_id,
                    "stage_pareto_front": [
                        {
                            "vm_count": vm_count,
                            "vm_spec_idx": vm_spec_idx,
                            "vm_spec_name": vm_spec_name,
                            "stage_predict_cost": stage_predict_cost,
                            "stage_predict_execution_time": stage_predict_execution_time,
                        }
                    ],
                    "success": True,
                    "error": None,
                }

            moo_result = self.mo_solver.solve(self.problem)
            moo_solve_time = time.time() - start_time
            moo_objs, moo_vars = moo_result

            # Convert to list format
            stage_pareto_front = []
            for i in range(len(moo_vars)):
                solution_vars = moo_vars[i]
                vm_count = int(solution_vars[f"vm_count_stage_{self.stage_id}"])
                moo_vm_spec_idx = int(solution_vars[f"vm_spec_stage_{self.stage_id}"])
                vm_spec_name = self.vm_types[moo_vm_spec_idx].name
                vm_spec_idx = self.vm_types_idx[vm_spec_name]
                stage_predict_cost = moo_objs[i][0]
                stage_predict_execution_time = moo_objs[i][1]
                stage_pareto_front.append(
                    {
                        "vm_count": vm_count,
                        "vm_spec_idx": vm_spec_idx,
                        "vm_spec_name": vm_spec_name,
                        "stage_predict_cost": float(stage_predict_cost),
                        "stage_predict_execution_time": float(stage_predict_execution_time),
                    }
                )

            elapsed_time = time.time() - start_time
            logger.info(
                f"Stage {self.stage_id} solving completed, moo_solve_time: {moo_solve_time:.2f}s, total time: {elapsed_time:.2f}s, found {len(stage_pareto_front)} solutions"
            )

            return {
                "stage_id": self.stage_id,
                "stage_pareto_front": stage_pareto_front,
                "success": True,
                "error": None,
            }

        except Exception as e:
            logger.error(f"Stage {self.stage_id} solving failed: {str(e)}")
            return {
                "stage_id": self.stage_id,
                "stage_pareto_front": None,
                "success": False,
                "error": str(e),
            }


class TwoTierUDAOMOOProblem:
    """Two-layer UDAO multi-objective optimization problem: first layer Stage level, second layer Query level"""

    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        vm_types: list[VMType],
        vm_types_idx: dict[str, int],
        ecs_manager: ECSManager,
        old_job_state: Optional[ScheduleJobState] = None,
        n_processes: Optional[int] = None,
        need_update_op_card: bool = True,
        only_init_stage: bool = False,
        shared_pool_mostly_ecs_type: Optional[str] = "ecs.c8i.large",
    ):
        self.config = config
        self.job_info = job_info
        self.vm_types = vm_types
        self.vm_types_idx = vm_types_idx
        self.name_to_moo_idx = {vm_type.name: idx for idx, vm_type in enumerate(vm_types)}
        self.only_init_stage = only_init_stage
        self.shared_pool_mostly_ecs_type = shared_pool_mostly_ecs_type
        self.ecs_manager = ecs_manager

        self.old_recommend_resource = old_job_state.recommend_resource if old_job_state else None
        self.old_stage_predict_execution_time = old_job_state.stage_predict_execution_time if old_job_state else None
        self.request_timestamp = old_job_state.request_timestamp if old_job_state else None
        self.num_stages = job_info.get_num_stages()
        self.n_processes = n_processes or min(self.num_stages, cpu_count())
        # Log file
        moo_eval_dir = self.config.run_data_dir / "moo_eval" / f"{job_info.job_record_name}_{job_info.job_id}"
        Path(moo_eval_dir).mkdir(parents=True, exist_ok=True)

        self.log_file = (
            moo_eval_dir / f"eval_log_t2udao_{job_info.job_record_name}_{job_info.job_id}_{int(time.time())}.jsonl"
        )
        self.evaluation_counter = 0
        if self.config.model_dir is None or not Path(self.config.model_dir).exists():
            raise ValueError("Model directory is not configured or does not exist, cannot proceed with resource recommendation.")

        if not self.config.enable_mock_predict and self.config.model_dir and need_update_op_card:
            self.word2vec_model_path = self.config.model_dir / "word2vec.model"
            self.tokenizer_path = self.config.model_dir / "word2vec_tokenizer.json"
            self.op_card_feature_builder = OpCardFeatureBuilder(self.word2vec_model_path, self.tokenizer_path)
            model_manager = get_model_manager()
            if not model_manager.is_loaded():
                logger.info(f"Initialize model manager, loading model directory: {self.config.model_dir}")
                model_manager.initialize(Path(self.config.model_dir))
            self.op_card_model = model_manager.get_op_card_model()
            self.job_info.update_op_card_predict(self.op_card_feature_builder, self.op_card_model)

        self.predict_model = PredictModel(config)
        # Store first layer results
        self.tier1_results: list[dict] = []
        self.predict_results: dict[str, JobPredictResult] = {}

    @staticmethod
    def solve_tier1_subproblem(args) -> dict:
        """Static function for solving first-layer subproblem"""
        (
            stage_id,
            config,
            job_info,
            vm_types,
            vm_types_idx,
            old_stage_recommend_resource,
            old_stage_predict_execution_time,
            log_file,
            only_init_stage,
            shared_pool_mostly_ecs_type,
        ) = args

        try:
            subproblem = StageOptimizationSubProblem(
                config=config,
                job_info=job_info,
                stage_id=stage_id,
                vm_types=vm_types,
                vm_types_idx=vm_types_idx,
                old_stage_resource=old_stage_recommend_resource,
                old_stage_predict_execution_time=old_stage_predict_execution_time,
                log_file=log_file,
                only_init_stage=only_init_stage,
                shared_pool_mostly_ecs_type=shared_pool_mostly_ecs_type,
            )

            return subproblem.solve()

        except Exception as e:
            return {
                "stage_id": stage_id,
                "stage_pareto_front": None,
                "success": False,
                "error": str(e),
            }

    def solve_tier1_parallel(self) -> list[dict]:
        """Parallel solve all Stage subproblems for first layer"""
        logger.info(f"Start first layer solving (Stage level), using {self.n_processes} processes")

        recommend_stage_ids = []
        for stage_id in range(1, self.num_stages + 1):
            if not self.only_init_stage:
                recommend_stage_ids.append(stage_id)
            elif self.job_info.is_leaf_stage(stage_id):
                recommend_stage_ids.append(stage_id)

        # Prepare parameters
        args_list = [
            (
                stage_id,
                self.config,
                self.job_info,
                self.vm_types,
                self.vm_types_idx,
                self.old_recommend_resource.get(stage_id, None) if self.old_recommend_resource else None,
                self.old_stage_predict_execution_time.get(stage_id, None)
                if self.old_stage_predict_execution_time
                else None,
                self.log_file,
                self.only_init_stage,
                self.shared_pool_mostly_ecs_type,
            )
            for stage_id in recommend_stage_ids
        ]

        # Parallel solve
        with Pool(processes=self.n_processes) as pool:
            results = pool.map(self.solve_tier1_subproblem, args_list)

        # Collect successful results
        successful_results = [r for r in results if r["success"]]
        failed_results = [r for r in results if not r["success"]]

        if failed_results:
            logger.warning(f"Warning: {len(failed_results)} Stage solving failed:")
            for result in failed_results:
                logger.warning(f"  Stage {result['stage_id']}: {result['error']}")

        logger.info(f"First layer solving completed, successfully solved {len(successful_results)} Stages")
        return successful_results

    def create_tier2_problem(self, tier1_results: list[dict]) -> MOProblem:
        """Create second-layer Query-level optimization problem based on first-layer results"""

        def query_cost_objective_func(
            input_variables: InputVariables, input_parameters: InputParameters = None
        ) -> th.Tensor:
            return self._evaluate_query_cost(input_variables, tier1_results)

        def query_runtime_objective_func(
            input_variables: InputVariables, input_parameters: InputParameters = None
        ) -> th.Tensor:
            return self._evaluate_query_runtime(input_variables, tier1_results)

        cost_objective = Objective(
            name="cost", minimize=True, function=query_cost_objective_func, lower=0, upper=float("inf")
        )

        runtime_objective = Objective(
            name="runtime", minimize=True, function=query_runtime_objective_func, lower=0, upper=float("inf")
        )

        # Define decision variables: select solution index from first layer for each Stage
        variables = {}
        for result in tier1_results:
            if result["success"] and result["stage_pareto_front"]:
                stage_id = result["stage_id"]
                num_solutions = len(result["stage_pareto_front"])
                # Select which solution from first layer
                variables[f"solution_idx_stage_{stage_id}"] = IntegerVariable(lower=0, upper=num_solutions - 1)

        return MOProblem(objectives=[cost_objective, runtime_objective], variables=variables, constraints=[])

    def _log_evaluation(
        self,
        recommend_resource: dict[int, StageResource],
        cost: float,
        time_ms: float,
        tier="tier2_query",
    ):
        """Log Query level evaluation results to JSONL file"""
        if not self.log_file:
            return

        log_entry: dict = {
            "timestamp": time.time(),
            "job_id": self.job_info.job_id,
            "evaluation_counter": self.evaluation_counter,
            "tier": tier,
            "configuration": {"stages": {}},
            "predictions": {
                "cost": float(cost),
                "time_ms": float(time_ms),
            },
        }

        # Record each stage's configuration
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
            logger.warning(f"Failed to write Query evaluation log: {e}")

    def _estimate_init_stage_cost_and_time(
        self,
        recommend_resource: dict[int, StageResource],
        stage_predict_execution_time: dict[int, float],
    ) -> tuple[float, float]:
        """Estimate cost and time for only initial stages"""
        job_estimate_cost = 0.0
        job_estimate_latency = 0.0
        for stage_id, stage_resource in recommend_resource.items():
            if not self.job_info.is_leaf_stage(stage_id):
                raise ValueError(
                    f"Non-initial stage {stage_id} found in recommend_resource while only_init_stage is True."
                )
            if stage_resource is None:
                logger.error(f"Stage resource not found for stage {stage_id}.")
                raise RuntimeError(f"Stage resource not found for stage {stage_id}.")
            if stage_resource.vm_spec_name not in self.name_to_moo_idx:
                logger.error(f"VM spec name {stage_resource.vm_spec_name} not recognized for stage {stage_id}.")
                raise RuntimeError(f"VM spec name {stage_resource.vm_spec_name} not recognized.")
            stage_predict_execution_time_ms = stage_predict_execution_time.get(stage_id)
            if stage_predict_execution_time_ms is None:
                logger.error(f"Predicted execution time not found for stage {stage_id}.")
                raise RuntimeError(f"Predicted execution time not found for stage {stage_id}.")

            job_estimate_cost += (
                stage_resource.vm_price_per_second * stage_resource.vm_count * stage_predict_execution_time_ms / 1000
            )
            job_estimate_latency = max(job_estimate_latency, stage_predict_execution_time_ms)
        return job_estimate_latency, job_estimate_cost

    def _evaluate_query_cost(self, input_variables: InputVariables, tier1_results: list[dict]) -> th.Tensor:
        """Evaluate Query-level cost"""
        costs = []

        # Process input data
        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {
                k: v.detach().cpu().numpy() if isinstance(v, th.Tensor) else np.array(v)
                for k, v in input_variables.items()
            }
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        for i in range(batch_size):
            # Build complete configuration based on selected index
            recommend_resource = dict[int, StageResource]()
            stage_predict_execution_time = {}
            solution_id_parts = []

            for result in tier1_results:
                if not result["success"]:
                    continue

                stage_id = result["stage_id"]
                solution_idx_key = f"solution_idx_stage_{stage_id}"

                if solution_idx_key in input_vars_np:
                    solution_idx = int(input_vars_np[solution_idx_key][i])
                    selected_solution = result["stage_pareto_front"][solution_idx]

                    vm_count = selected_solution["vm_count"]
                    vm_spec_name = selected_solution["vm_spec_name"]
                    vm_spec_idx = selected_solution["vm_spec_idx"]
                    recommend_resource[stage_id] = StageResource(
                        vm_count=vm_count, vm_spec_idx=vm_spec_idx, vm_spec_name=vm_spec_name
                    )
                    stage_predict_execution_time[stage_id] = selected_solution["stage_predict_execution_time"]

                    solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            if solution_id in self.predict_results:
                costs.append(float(self.predict_results[solution_id].job_predict_cost))
                continue
            else:
                if self.only_init_stage:
                    job_estimate_latency, job_estimate_cost = self._estimate_init_stage_cost_and_time(
                        recommend_resource, stage_predict_execution_time
                    )
                    stage_predict_start_times = {stage_id: 0 for stage_id in recommend_resource.keys()}
                else:
                    # Predict overall cost
                    job_state = ScheduleJobState(
                        config=self.config,
                        job_id=self.job_info.job_id,
                        job_info=self.job_info,
                        recommend_resource=recommend_resource,
                    )
                    job_state.stage_predict_execution_time = stage_predict_execution_time
                    job_state.request_timestamp = self.request_timestamp
                    job_state = self.ecs_manager.estimate_stage_cold_start_time(job_state)
                    job_estimate_latency, job_estimate_runtime, job_estimate_cost = job_state.estimate()
                    stage_predict_start_times = job_state.stage_predict_start_times
                self.predict_results[solution_id] = JobPredictResult(
                    job_predict_time_ms=job_estimate_latency,
                    job_predict_cost=job_estimate_cost,
                    stage_predict_execution_time=stage_predict_execution_time,
                    stage_predict_start_times=stage_predict_start_times,
                )
                costs.append(float(job_estimate_cost))
            self._log_evaluation(recommend_resource, job_estimate_cost, job_estimate_latency)
            self.evaluation_counter += 1
        return th.tensor(costs, dtype=th.float32, requires_grad=True)

    def _evaluate_query_runtime(self, input_variables: InputVariables, tier1_results: list[dict]) -> th.Tensor:
        """Evaluate Query-level runtime"""
        execution_times = []

        first_var = list(input_variables.keys())[0]
        if isinstance(input_variables[first_var], th.Tensor):
            batch_size = input_variables[first_var].shape[0]
            input_vars_np = {
                k: v.detach().cpu().numpy() if isinstance(v, th.Tensor) else np.array(v)
                for k, v in input_variables.items()
            }
        elif isinstance(input_variables[first_var], np.ndarray):
            batch_size = len(input_variables[first_var])
            input_vars_np = input_variables
        else:
            batch_size = 1
            input_vars_np = {k: np.array([v]) for k, v in input_variables.items()}

        for i in range(batch_size):
            recommend_resource = {}
            stage_predict_execution_time = {}
            solution_id_parts = []

            for result in tier1_results:
                if not result["success"]:
                    continue

                stage_id = result["stage_id"]
                solution_idx_key = f"solution_idx_stage_{stage_id}"

                if solution_idx_key in input_vars_np:
                    solution_idx = int(input_vars_np[solution_idx_key][i])
                    selected_solution = result["stage_pareto_front"][solution_idx]

                    vm_count = selected_solution["vm_count"]
                    vm_spec_name = selected_solution["vm_spec_name"]
                    vm_spec_idx = selected_solution["vm_spec_idx"]
                    recommend_resource[stage_id] = StageResource(
                        vm_count=vm_count, vm_spec_idx=vm_spec_idx, vm_spec_name=vm_spec_name
                    )
                    stage_predict_execution_time[stage_id] = selected_solution["stage_predict_execution_time"]

                    solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            if solution_id in self.predict_results:
                execution_times.append(float(self.predict_results[solution_id].job_predict_time_ms))
                continue
            else:
                if self.only_init_stage:
                    job_estimate_latency, job_estimate_cost = self._estimate_init_stage_cost_and_time(
                        recommend_resource, stage_predict_execution_time
                    )
                    stage_predict_start_times = {stage_id: 0 for stage_id in recommend_resource.keys()}
                else:
                    # Predict overall cost
                    job_state = ScheduleJobState(
                        config=self.config,
                        job_id=self.job_info.job_id,
                        job_info=self.job_info,
                        recommend_resource=recommend_resource,
                    )
                    job_state.stage_predict_execution_time = stage_predict_execution_time
                    job_state.request_timestamp = self.request_timestamp
                    job_state = self.ecs_manager.estimate_stage_cold_start_time(job_state)
                    job_estimate_latency, job_estimate_runtime, job_estimate_cost = job_state.estimate()
                    stage_predict_start_times = job_state.stage_predict_start_times
                self.predict_results[solution_id] = JobPredictResult(
                    job_predict_time_ms=job_estimate_latency,
                    job_predict_cost=job_estimate_cost,
                    stage_predict_execution_time=stage_predict_execution_time,
                    stage_predict_start_times=stage_predict_start_times,
                )
                execution_times.append(float(job_estimate_latency))

        return th.tensor(execution_times, dtype=th.float32, requires_grad=True)

    def solve(self) -> tuple[np.ndarray, np.ndarray]:
        """Execute two-layer optimization"""
        logger.info("Start two-layer UDAO optimization")

        # First layer: Stage level optimization
        solve_t1_start = time.time()
        self.tier1_results = self.solve_tier1_parallel()
        solve_t1_end = time.time()
        logger.info(f"First layer solving time: {solve_t1_end - solve_t1_start:.2f} seconds")

        if not self.tier1_results:
            raise ValueError("No successful solutions in first layer, cannot continue second layer optimization")

        # Second layer: Query level optimization
        logger.info("Start second layer solving (Query level)")
        solve_t2_start = time.time()

        tier2_problem = self.create_tier2_problem(self.tier1_results)

        # Configure solver
        so_solver = MOGD(
            MOGD.Params(
                learning_rate=1e-3,
                max_iters=100,
                max_time=2000,  # ms
                patience=10,
                multistart=1,
                objective_stress=2,
            )
        )

        mo_solver = SequentialProgressiveFrontier(solver=so_solver, params=SequentialProgressiveFrontier.Params())

        moo_result = mo_solver.solve(tier2_problem)

        solve_t2_end = time.time()
        logger.info(f"Second layer solving time: {solve_t2_end - solve_t2_start:.2f} seconds")
        logger.info("Two-layer optimization completed")

        return moo_result

    def result_to_policies(self, moo_result: tuple[np.ndarray, np.ndarray]) -> list[RecommendPolicy]:
        """Convert results to recommended policy list"""
        policies = []
        moo_objs, moo_vars = moo_result
        cost_objs, runtime_objs = moo_objs[:, 0], moo_objs[:, 1]

        for i in range(len(moo_vars)):
            solution_vars = moo_vars[i]

            vm_counts = dict[int, int]()
            vm_specs_idx = dict[int, int]()
            vm_specs_name = dict[int, str]()
            solution_id_parts = []

            # Extract selected configuration from first layer results
            for result in self.tier1_results:
                if not result["success"]:
                    continue

                stage_id = result["stage_id"]
                solution_idx_key = f"solution_idx_stage_{stage_id}"

                if solution_idx_key in solution_vars:
                    solution_idx = int(solution_vars[solution_idx_key])
                    selected_solution = result["stage_pareto_front"][solution_idx]

                    vm_count = selected_solution["vm_count"]
                    vm_spec_name = selected_solution["vm_spec_name"]
                    vm_spec_idx = selected_solution["vm_spec_idx"]

                    vm_counts[stage_id] = vm_count
                    vm_specs_idx[stage_id] = vm_spec_idx
                    vm_specs_name[stage_id] = vm_spec_name
                    solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            predict_result = self.predict_results.get(solution_id)

            if predict_result is None:
                logger.warning(f"Prediction result not found: {solution_id}")
                continue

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
        """Select best policy"""
        moo_objs, moo_vars = moo_result

        best_idx = (
            self._find_elbow_solution(moo_objs)
            if self.config.best_policy == "elbow"
            else self._find_wun_solution(moo_objs, wun_weight=self.config.wun_weight)
        )

        solution_vars = moo_vars[best_idx]

        vm_counts = dict[int, int]()
        vm_specs_idx = dict[int, int]()
        vm_specs_name = dict[int, str]()
        solution_id_parts = []

        for result in self.tier1_results:
            if not result["success"]:
                continue

            stage_id = result["stage_id"]
            solution_idx_key = f"solution_idx_stage_{stage_id}"

            if solution_idx_key in solution_vars:
                solution_idx = int(solution_vars[solution_idx_key])
                selected_solution = result["stage_pareto_front"][solution_idx]

                vm_count = selected_solution["vm_count"]
                vm_spec_name = selected_solution["vm_spec_name"]
                vm_spec_idx = selected_solution["vm_spec_idx"]

                vm_counts[stage_id] = vm_count
                vm_specs_idx[stage_id] = vm_spec_idx
                vm_specs_name[stage_id] = vm_spec_name
                solution_id_parts.append(f"{vm_count}-{vm_spec_idx}")

        solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
        predict_result = self.predict_results.get(solution_id)

        if predict_result is None:
            raise ValueError(f"Prediction result not found: {solution_id}")

        job_cost, job_execution_time = moo_objs[best_idx]
        logger.debug(f"Selected optimal solution #{best_idx}: cost={job_cost:.5f}, time={job_execution_time:.5f}")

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
        """Select optimal solution using WUN strategy"""
        if F is None or len(F) == 0:
            raise ValueError("Pareto frontier is empty, cannot select solution")
        if len(F) == 1:
            logger.info("Pareto frontier has only one solution, directly select it")
            return 0

        if wun_weight is None:
            wun_weight = np.array([0.5, 0.5])

        logger.info(f"WUN weight: cost={wun_weight[0]:.2f}, time={wun_weight[1]:.2f}")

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
        """Select optimal solution using elbow method"""
        costs = F[:, 0]
        times = F[:, 1]

        norm_costs = (costs - costs.min()) / (costs.max() - costs.min() + 1e-8)
        norm_times = (times - times.min()) / (times.max() - times.min() + 1e-8)
        points = np.stack([norm_costs, norm_times], axis=1)

        idx_cost_min = np.argmin(norm_costs)
        idx_time_min = np.argmin(norm_times)
        p1 = points[idx_cost_min]
        p2 = points[idx_time_min]

        def point_line_distance(point, line_start, line_end):
            if np.allclose(line_start, line_end):
                return np.linalg.norm(point - line_start)
            return np.abs(np.cross(line_end - line_start, line_start - point)) / np.linalg.norm(line_end - line_start)

        distances = np.array([point_line_distance(pt, p1, p2) for pt in points])
        return int(np.argmax(distances))
