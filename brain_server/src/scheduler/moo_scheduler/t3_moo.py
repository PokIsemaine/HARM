import json
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
from multiprocessing import Pool, cpu_count
import numpy as np
import torch as th
from loguru import logger

from common.bs_config import BSConfig
from common.job_info import JobInfo
from common.recommend_policy import RecommendPolicy
from predict_model.feature_util.feature_builder import OpCardFeatureBuilder
from predict_model.model_manager import get_model_manager
from predict_model.models.card_model import OpCardModel
from predict_model.predict import JobPredictResult, PredictModel
from scheduler.common.job_state import ScheduleJobState
from scheduler.common.stage_resource import StageResource
from server_resource.vm_type import VMType
from udao.optimization.concepts.utils import InputVariables, InputParameters
from udao.optimization.concepts import Objective, IntegerVariable
from udao.optimization.concepts.problem import MOProblem
from udao.optimization.moo.progressive_frontier import SequentialProgressiveFrontier
from udao.optimization.soo.mogd import MOGD


class InstanceOptimizationSubProblem:
    """First-level subproblem: Optimization for single Stage and single VM Type (Instance Level)"""

    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        stage_id: int,
        vm_type: VMType,
        vm_type_idx: int,
        log_file: Optional[str] = None,
    ):
        self.config = config
        self.job_info = job_info
        self.job_id = job_info.job_id
        self.stage_id = stage_id
        self.stage_info = job_info.stages[stage_id]
        self.vm_type = vm_type
        self.vm_type_idx = vm_type_idx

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
                max_iters=20,  # Reduce iteration count since the space is small
                max_time=100,  # ms
                patience=3,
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

        # Cost Objective
        def cost_objective_func(
            input_variables: InputVariables,
            input_parameters: InputParameters = None,
        ) -> th.Tensor:
            return self._evaluate_cost(input_variables)

        # Runtime Objective
        def runtime_objective_func(
            input_variables: InputVariables,
            input_parameters: InputParameters = None,
        ) -> th.Tensor:
            return self._evaluate_runtime(input_variables)

        cost_objective = Objective(
            name="cost",
            minimize=True,
            function=cost_objective_func,
            lower=0,
            upper=float("inf"),
        )

        runtime_objective = Objective(
            name="runtime",
            minimize=True,
            function=runtime_objective_func,
            lower=0,
            upper=float("inf"),
        )

        # Variables
        variables = {}
        stage = self.job_info.stages[self.stage_id]
        lower_bound = 1
        upper_bound = min(self.config.max_vm_count, stage.stage_partitions)

        # WUN Weight logic (simplified for Instance level, or keep same)
        if self.config.wun_weight and self.config.importance_choice:
            cost_weight = self.config.wun_weight[0]
            time_weight = self.config.wun_weight[1]
            max_adjust = max(1, stage.stage_partitions // 2)
            bias = time_weight - cost_weight

            if cost_weight > time_weight:
                delta = int(round(max_adjust * (-bias)))
                upper_bound = max(lower_bound, upper_bound - delta)
            elif time_weight > cost_weight:
                delta = int(round(max_adjust * bias))
                lower_bound = min(upper_bound, lower_bound + delta)

        variables[f"vm_count_stage_{self.stage_id}"] = IntegerVariable(lower=lower_bound, upper=upper_bound)

        return MOProblem(
            objectives=[cost_objective, runtime_objective],
            variables=variables,
            constraints=[],
        )

    def _log_evaluation(
        self,
        vm_count: int,
        cost: float,
        time_ms: float,
        tier="tier1_instance",
    ):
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
                "vm_spec_idx": int(self.vm_type_idx),
                "vm_spec_name": self.vm_type.name,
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
            logger.warning(f"Failed to write Instance evaluation log: {e}")

    def _evaluate_cost(self, input_variables: InputVariables) -> th.Tensor:
        costs = []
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
            vm_count = int(input_vars_np[f"vm_count_stage_{self.stage_id}"][i])
            stage_resource = StageResource(
                vm_count=vm_count, vm_spec_idx=self.vm_type_idx, vm_spec_name=self.vm_type.name
            )

            predict_id = f"{self.job_id}_stage{self.stage_id}_{vm_count}-{self.vm_type_idx}"
            if predict_id in self.predict_cache:
                stage_predict_execution_time = self.predict_cache[predict_id]
            else:
                stage_predict_execution_time = self.predict_model.stage_predict(self.stage_info, stage_resource)
                self.predict_cache[predict_id] = stage_predict_execution_time

            stage_predict_cost = stage_predict_execution_time / 1000 * vm_count * self.vm_type.price_per_hour / 3600.0
            costs.append(float(stage_predict_cost))
            self._log_evaluation(vm_count, stage_predict_cost, stage_predict_execution_time)
            self.evaluation_counter += 1
        return th.tensor(costs, dtype=th.float32, requires_grad=True)

    def _evaluate_runtime(self, input_variables: InputVariables) -> th.Tensor:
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
            vm_count = int(input_vars_np[f"vm_count_stage_{self.stage_id}"][i])
            stage_resource = StageResource(
                vm_count=vm_count, vm_spec_idx=self.vm_type_idx, vm_spec_name=self.vm_type.name
            )

            predict_id = f"{self.job_id}_stage{self.stage_id}_{vm_count}-{self.vm_type_idx}"
            if predict_id in self.predict_cache:
                stage_predict_execution_time = self.predict_cache[predict_id]
            else:
                stage_predict_execution_time = self.predict_model.stage_predict(self.stage_info, stage_resource)
                self.predict_cache[predict_id] = stage_predict_execution_time

            execution_times.append(float(stage_predict_execution_time))

        return th.tensor(execution_times, dtype=th.float32, requires_grad=True)

    def solve(self) -> List[Dict[str, Any]]:
        """Solve Instance level optimization problem"""
        try:
            moo_result = self.mo_solver.solve(self.problem)
            moo_objs, moo_vars = moo_result

            results = []
            for i in range(len(moo_vars)):
                solution_vars = moo_vars[i]
                vm_count = int(solution_vars[f"vm_count_stage_{self.stage_id}"])
                stage_predict_cost = moo_objs[i][0]
                stage_predict_execution_time = moo_objs[i][1]

                results.append(
                    {
                        "vm_count": vm_count,
                        "vm_spec_idx": self.vm_type_idx,
                        "vm_spec_name": self.vm_type.name,
                        "stage_predict_cost": float(stage_predict_cost),
                        "stage_predict_execution_time": float(stage_predict_execution_time),
                    }
                )
            return results
        except Exception as e:
            logger.error(f"Instance Level Solve Error for {self.vm_type.name}: {e}")
            return []


class StageOptimizationSubProblem:
    """Second-level subproblem: Multi-objective optimization for a single Stage (Stage Level)"""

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
        self.stage_id = stage_id
        self.vm_types = vm_types
        self.vm_types_idx = vm_types_idx
        self.old_stage_resource = old_stage_resource
        self.old_stage_predict_execution_time = old_stage_predict_execution_time
        self.log_file = log_file
        self.only_init_stage = only_init_stage
        self.shared_pool_mostly_ecs_type = shared_pool_mostly_ecs_type

    def solve(self) -> dict:
        """Solve Stage level optimization problem (serial call to Instance layer)"""
        logger.info(f"Start solving Stage {self.stage_id} optimization problem (Stage Level)")
        start_time = time.time()

        # 1. Check if using historical resources
        if (
            self.job_info.is_success_stage(self.stage_id)
            or self.stage_id in self.job_info.scheduled_stages
            or ((not self.only_init_stage) and self.job_info.is_leaf_stage(self.stage_id))
        ):
            logger.info(f"Stage {self.stage_id} succeeded/scheduled, using historical resources as the only solution")
            if self.old_stage_resource is None or self.old_stage_predict_execution_time is None:
                return {
                    "stage_id": self.stage_id,
                    "stage_pareto_front": None,
                    "success": False,
                    "error": "Missing old resource info",
                }

            vm_spec_name = self.old_stage_resource.vm_spec_name
            vm_count = self.old_stage_resource.vm_count
            vm_spec_idx = self.old_stage_resource.vm_spec_idx
            price = 0.0
            for vt in self.vm_types:
                if vt.name == vm_spec_name:
                    price = vt.price_per_hour
                    break

            stage_predict_execution_time = self.old_stage_predict_execution_time
            stage_predict_cost = stage_predict_execution_time / 1000 * vm_count * price / 3600.0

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

        # 2. Determine VM Types to optimize
        target_vm_types = self.vm_types
        if self.only_init_stage and self.job_info.is_leaf_stage(self.stage_id):
            preferred_type = self.shared_pool_mostly_ecs_type or "ecs.c8i.large"
            target_vm_types = [vt for vt in self.vm_types if vt.name == preferred_type]
            if not target_vm_types:
                logger.warning(f"Preferred VM type {preferred_type} not found, falling back to all VM types")
                target_vm_types = self.vm_types
            else:
                logger.info(f"Init stage only optimizing preferred VM type: {preferred_type}")

        # 3. Serial solve Instance Level problem (to avoid nested processes)
        all_solutions = []
        for vm_type in target_vm_types:
            try:
                instance_problem = InstanceOptimizationSubProblem(
                    config=self.config,
                    job_info=self.job_info,
                    stage_id=self.stage_id,
                    vm_type=vm_type,
                    vm_type_idx=self.vm_types_idx[vm_type.name],
                    log_file=self.log_file,
                )
                solutions = instance_problem.solve()
                all_solutions.extend(solutions)
            except Exception as e:
                logger.error(f"Instance Level Solve Error for VM Type {vm_type.name}: {e}")

        # 4. Calculate Stage level Pareto Front
        pareto_front = self._filter_pareto_front(all_solutions)

        elapsed_time = time.time() - start_time
        logger.info(
            f"Stage {self.stage_id} solving completed, total time: {elapsed_time:.2f}s, "
            f"Instance solutions: {len(all_solutions)} -> Pareto solutions: {len(pareto_front)}"
        )

        return {
            "stage_id": self.stage_id,
            "stage_pareto_front": pareto_front,
            "success": True,
            "error": None,
        }

    def _filter_pareto_front(self, solutions: List[Dict]) -> List[Dict]:
        """Filter Pareto frontier solutions"""
        if not solutions:
            return []

        sorted_solutions = sorted(solutions, key=lambda x: (x["stage_predict_cost"], x["stage_predict_execution_time"]))

        pareto_front = []
        min_time = float("inf")

        for sol in sorted_solutions:
            time_val = sol["stage_predict_execution_time"]
            if time_val < min_time:
                pareto_front.append(sol)
                min_time = time_val

        return pareto_front


class ThreeTierUDAOMOOProblem:
    """Three-layer UDAO multi-objective optimization problem: Instance -> Stage -> Query"""

    def __init__(
        self,
        config: BSConfig,
        job_info: JobInfo,
        vm_types: list[VMType],
        vm_types_idx: dict[str, int],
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

        self.old_recommend_resource = old_job_state.recommend_resource if old_job_state else None
        self.old_stage_predict_execution_time = old_job_state.stage_predict_execution_time if old_job_state else None
        self.request_timestamp = old_job_state.request_timestamp if old_job_state else None
        self.num_stages = job_info.get_num_stages()

        # Calculate appropriate number of processes: Stage count * VM type count
        recommend_stage_count = sum(
            1
            for stage_id in range(1, self.num_stages + 1)
            if not self.only_init_stage or self.job_info.is_leaf_stage(stage_id)
        )
        max_parallel_tasks = recommend_stage_count * len(vm_types)
        self.n_processes = n_processes or min(max_parallel_tasks, cpu_count())

        # Log file
        moo_eval_dir = self.config.run_data_dir / "moo_eval" / f"{job_info.job_record_name}_{job_info.job_id}"
        Path(moo_eval_dir).mkdir(parents=True, exist_ok=True)

        self.log_file = (
            moo_eval_dir / f"eval_log_t3udao_{job_info.job_record_name}_{job_info.job_id}_{int(time.time())}.jsonl"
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
        self.stage_results: list[dict] = []
        self.predict_results: dict[str, JobPredictResult] = {}

    @staticmethod
    def solve_instance_task(args: tuple) -> Dict[str, Any]:
        """
        Static method: Solve single Instance level task (Stage + VM Type combination)
        Return format: {"stage_id": int, "vm_type_name": str, "solutions": List[Dict]}
        """
        (
            config,
            job_info,
            stage_id,
            vm_type,
            vm_type_idx,
            log_file,
        ) = args

        try:
            instance_problem = InstanceOptimizationSubProblem(
                config=config,
                job_info=job_info,
                stage_id=stage_id,
                vm_type=vm_type,
                vm_type_idx=vm_type_idx,
                log_file=log_file,
            )
            solutions = instance_problem.solve()

            return {
                "stage_id": stage_id,
                "vm_type_name": vm_type.name,
                "solutions": solutions,
                "success": True,
                "error": None,
            }
        except Exception as e:
            logger.error(f"Instance task failed for Stage {stage_id}, VM {vm_type.name}: {e}")
            return {
                "stage_id": stage_id,
                "vm_type_name": vm_type.name,
                "solutions": [],
                "success": False,
                "error": str(e),
            }

    def solve_all_instances_parallel(self) -> Dict[int, List[Dict]]:
        """
        Parallel solve all Instance level tasks
        Return: {stage_id: [solutions for all VM types]}
        """
        logger.info("Start Instance layer parallel solving")

        # 1. Determine Stages to optimize
        recommend_stage_ids = []
        for stage_id in range(1, self.num_stages + 1):
            if not self.only_init_stage:
                recommend_stage_ids.append(stage_id)
            elif self.job_info.is_leaf_stage(stage_id):
                recommend_stage_ids.append(stage_id)

        # 2. Determine target VM Types for each Stage
        stage_vm_types_map = {}
        for stage_id in recommend_stage_ids:
            target_vm_types = self.vm_types

            if self.only_init_stage and self.job_info.is_leaf_stage(stage_id):
                preferred_type = self.shared_pool_mostly_ecs_type or "ecs.c8i.large"
                target_vm_types = [vt for vt in self.vm_types if vt.name == preferred_type]
                if not target_vm_types:
                    logger.warning(f"Stage {stage_id}: Preferred VM type {preferred_type} not found, using all VM types")
                    target_vm_types = self.vm_types
                else:
                    logger.info(f"Stage {stage_id}: Only optimizing preferred VM type {preferred_type}")

            stage_vm_types_map[stage_id] = target_vm_types

        # 3. Build all Instance level task parameters (flattened)
        instance_tasks = []
        for stage_id in recommend_stage_ids:
            for vm_type in stage_vm_types_map[stage_id]:
                instance_tasks.append(
                    (
                        self.config,
                        self.job_info,
                        stage_id,
                        vm_type,
                        self.vm_types_idx[vm_type.name],
                        self.log_file,
                    )
                )

        logger.info(f"Created {len(instance_tasks)} Instance level tasks in total")

        # 4. Parallel execute all Instance tasks
        start_time = time.time()
        with Pool(processes=min(self.n_processes, cpu_count(), len(instance_tasks))) as pool:
            instance_results = pool.map(self.solve_instance_task, instance_tasks)

        elapsed_time = time.time() - start_time
        logger.info(f"Instance layer parallel solving completed, time: {elapsed_time:.2f}s")

        # 5. Aggregate results by Stage
        stage_solutions_map = {}
        for result in instance_results:
            stage_id = result["stage_id"]
            if result["success"]:
                if stage_id not in stage_solutions_map:
                    stage_solutions_map[stage_id] = []
                stage_solutions_map[stage_id].extend(result["solutions"])
            else:
                logger.warning(f"Stage {stage_id}, VM {result['vm_type_name']} solving failed: {result['error']}")

        return stage_solutions_map

    def aggregate_stage_results(self, stage_solutions_map: Dict[int, List[Dict]]) -> List[dict]:
        """
        Aggregate Instance results to Stage level results
        """
        logger.info("Start aggregating Instance results to Stage level")
        stage_results = []

        for stage_id in range(1, self.num_stages + 1):
            # 1. Check if using historical resources
            if (
                self.job_info.is_success_stage(stage_id)
                or stage_id in self.job_info.scheduled_stages
                or ((not self.only_init_stage) and self.job_info.is_leaf_stage(stage_id))
            ):
                if self.old_recommend_resource and stage_id in self.old_recommend_resource:
                    old_resource = self.old_recommend_resource[stage_id]
                    old_time = (
                        self.old_stage_predict_execution_time.get(stage_id)
                        if self.old_stage_predict_execution_time
                        else None
                    )

                    if old_resource and old_time:
                        vm_spec_name = old_resource.vm_spec_name
                        vm_count = old_resource.vm_count
                        vm_spec_idx = old_resource.vm_spec_idx

                        price = 0.0
                        for vt in self.vm_types:
                            if vt.name == vm_spec_name:
                                price = vt.price_per_hour
                                break

                        stage_predict_cost = old_time / 1000 * vm_count * price / 3600.0

                        stage_results.append(
                            {
                                "stage_id": stage_id,
                                "stage_pareto_front": [
                                    {
                                        "vm_count": vm_count,
                                        "vm_spec_idx": vm_spec_idx,
                                        "vm_spec_name": vm_spec_name,
                                        "stage_predict_cost": stage_predict_cost,
                                        "stage_predict_execution_time": old_time,
                                    }
                                ],
                                "success": True,
                                "error": None,
                            }
                        )
                        logger.info(f"Stage {stage_id}: Using historical resources")
                        continue

            # 2. Use Instance layer solving results
            if stage_id in stage_solutions_map:
                all_solutions = stage_solutions_map[stage_id]
                pareto_front = self._filter_pareto_front(all_solutions)

                stage_results.append(
                    {
                        "stage_id": stage_id,
                        "stage_pareto_front": pareto_front,
                        "success": True,
                        "error": None,
                    }
                )
                logger.info(f"Stage {stage_id}: Instance solutions {len(all_solutions)} -> Pareto solutions {len(pareto_front)}")
            else:
                logger.warning(f"Stage {stage_id}: No available Instance solutions")
                stage_results.append(
                    {
                        "stage_id": stage_id,
                        "stage_pareto_front": None,
                        "success": False,
                        "error": "No instance solutions",
                    }
                )

        return stage_results

    def _filter_pareto_front(self, solutions: List[Dict]) -> List[Dict]:
        """Filter Pareto frontier solutions"""
        if not solutions:
            return []

        sorted_solutions = sorted(solutions, key=lambda x: (x["stage_predict_cost"], x["stage_predict_execution_time"]))

        pareto_front = []
        min_time = float("inf")

        for sol in sorted_solutions:
            time_val = sol["stage_predict_execution_time"]
            if time_val < min_time:
                pareto_front.append(sol)
                min_time = time_val

        return pareto_front

    @staticmethod
    def solve_stage_subproblem(args) -> dict:
        """Static function for solving Stage layer subproblem"""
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

    def solve_stages_parallel(self) -> list[dict]:
        """Parallel solve all Stage subproblems"""
        logger.info(f"Start Stage layer solving, using {self.n_processes} processes")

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
            results = pool.map(self.solve_stage_subproblem, args_list)

        # Collect successful results
        successful_results = [r for r in results if r["success"]]
        failed_results = [r for r in results if not r["success"]]

        if failed_results:
            logger.warning(f"Warning: {len(failed_results)} Stage solving failed:")
            for result in failed_results:
                logger.warning(f"  Stage {result['stage_id']}: {result['error']}")

        logger.info(f"Stage layer solving completed, successfully solved {len(successful_results)} Stages")
        return successful_results

    def create_query_problem(self, stage_results: list[dict]) -> MOProblem:
        """Create Query level optimization problem based on Stage layer results"""

        def query_cost_objective_func(
            input_variables: InputVariables, input_parameters: InputParameters = None
        ) -> th.Tensor:
            return self._evaluate_query_cost(input_variables, stage_results)

        def query_runtime_objective_func(
            input_variables: InputVariables, input_parameters: InputParameters = None
        ) -> th.Tensor:
            return self._evaluate_query_runtime(input_variables, stage_results)

        cost_objective = Objective(
            name="cost", minimize=True, function=query_cost_objective_func, lower=0, upper=float("inf")
        )

        runtime_objective = Objective(
            name="runtime", minimize=True, function=query_runtime_objective_func, lower=0, upper=float("inf")
        )

        # Define decision variables: select solution index from Stage Pareto Front for each Stage
        variables = {}
        for result in stage_results:
            if result["success"] and result["stage_pareto_front"]:
                stage_id = result["stage_id"]
                num_solutions = len(result["stage_pareto_front"])
                variables[f"solution_idx_stage_{stage_id}"] = IntegerVariable(lower=0, upper=num_solutions - 1)

        return MOProblem(objectives=[cost_objective, runtime_objective], variables=variables, constraints=[])

    def _log_evaluation(
        self,
        recommend_resource: dict[int, StageResource],
        cost: float,
        time_ms: float,
        tier="tier3_query",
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
                continue
            if stage_resource is None:
                continue
            if stage_resource.vm_spec_name not in self.name_to_moo_idx:
                continue
            stage_predict_execution_time_ms = stage_predict_execution_time.get(stage_id)
            if stage_predict_execution_time_ms is None:
                continue

            job_estimate_cost += (
                stage_resource.vm_price_per_second * stage_resource.vm_count * stage_predict_execution_time_ms / 1000
            )
            job_estimate_latency = max(job_estimate_latency, stage_predict_execution_time_ms)
        return job_estimate_latency, job_estimate_cost

    def _evaluate_query_cost(self, input_variables: InputVariables, tier1_results: list[dict]) -> th.Tensor:
        """Evaluate Query level cost"""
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

                    solution_id_parts.append(
                        f"{stage_id}-{selected_solution['vm_count']}-{selected_solution['vm_spec_idx']}"
                    )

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
                    job_estimate_latency, job_estimate_runtime, job_estimate_cost = job_state.estimate(
                        stage_cold_start_times=None
                    )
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
        """Evaluate Query level runtime"""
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

                    solution_id_parts.append(
                        f"{stage_id}-{selected_solution['vm_count']}-{selected_solution['vm_spec_idx']}"
                    )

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
                    job_estimate_latency, job_estimate_runtime, job_estimate_cost = job_state.estimate(
                        stage_cold_start_times=None
                    )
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
        """Execute three-layer optimization (Instance layer parallel)"""
        logger.info("Start three-layer UDAO optimization (Instance parallel -> Stage aggregation -> Query)")

        # Instance layer parallel solving
        solve_instance_start = time.time()
        stage_solutions_map = self.solve_all_instances_parallel()
        solve_instance_end = time.time()
        logger.info(f"Instance layer solving time: {solve_instance_end - solve_instance_start:.2f}s")

        # Stage layer aggregation
        solve_stage_start = time.time()
        self.stage_results = self.aggregate_stage_results(stage_solutions_map)
        solve_stage_end = time.time()
        logger.info(f"Stage layer aggregation time: {solve_stage_end - solve_stage_start:.2f}s")

        if not self.stage_results:
            raise ValueError("No successful solutions in Stage layer, cannot continue Query layer optimization")

        # Query layer optimization
        logger.info("Start Query layer solving")
        solve_query_start = time.time()

        query_problem = self.create_query_problem(self.stage_results)

        so_solver = MOGD(
            MOGD.Params(
                learning_rate=1e-3,
                max_iters=100,
                max_time=2000,
                patience=10,
                multistart=1,
                objective_stress=2,
            )
        )

        mo_solver = SequentialProgressiveFrontier(solver=so_solver, params=SequentialProgressiveFrontier.Params())

        moo_result = mo_solver.solve(query_problem)

        solve_query_end = time.time()
        logger.info(f"Query layer solving time: {solve_query_end - solve_query_start:.2f}s")
        logger.info("Three-layer optimization completed")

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

            # Extract selected configuration from Stage layer results
            for result in self.stage_results:
                if not result["success"]:
                    continue
                stage_id = result["stage_id"]
                solution_idx_key = f"solution_idx_stage_{stage_id}"

                if solution_idx_key in solution_vars:
                    solution_idx = int(solution_vars[solution_idx_key])
                    selected_solution = result["stage_pareto_front"][solution_idx]

                    vm_counts[stage_id] = selected_solution["vm_count"]
                    vm_specs_idx[stage_id] = selected_solution["vm_spec_idx"]
                    vm_specs_name[stage_id] = selected_solution["vm_spec_name"]
                    solution_id_parts.append(
                        f"{stage_id}-{selected_solution['vm_count']}-{selected_solution['vm_spec_idx']}"
                    )

            solution_id = f"{self.job_info.job_id}" + "_".join(solution_id_parts)
            predict_result = self.predict_results.get(solution_id)

            if predict_result is None:
                logger.warning(f"Prediction result not found: {solution_id}, skipping this policy")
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

        best_idx = self._find_wun_solution(moo_objs, wun_weight=self.config.wun_weight)

        solution_vars = moo_vars[best_idx]

        vm_counts = dict[int, int]()
        vm_specs_idx = dict[int, int]()
        vm_specs_name = dict[int, str]()
        solution_id_parts = []

        for result in self.stage_results:
            if not result["success"]:
                continue

            stage_id = result["stage_id"]
            solution_idx_key = f"solution_idx_stage_{stage_id}"

            if solution_idx_key in solution_vars:
                solution_idx = int(solution_vars[solution_idx_key])
                selected_solution = result["stage_pareto_front"][solution_idx]

                vm_counts[stage_id] = selected_solution["vm_count"]
                vm_specs_idx[stage_id] = selected_solution["vm_spec_idx"]
                vm_specs_name[stage_id] = selected_solution["vm_spec_name"]
                solution_id_parts.append(
                    f"{stage_id}-{selected_solution['vm_count']}-{selected_solution['vm_spec_idx']}"
                )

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
