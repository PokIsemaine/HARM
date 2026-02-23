import argparse
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional
import grpc

from loguru import logger

from common.bs_config import load_config
from common.job_info import SubmitMode, parse_schedule_job
from common.stage_operators import StageOperator, parse_operator_metrics, parse_stage_operators
from resource_manager.ecs_manager import ECSManager
from resource_manager.executor_manager import ExecutorManager
from scheduler.moo_scheduler.moo_scheduler import MOOScheduler

from proto.brain_server_pb2 import ScheduleResult, BsRegisterExecutor, Result  # type: ignore
import proto.brain_server_pb2_grpc as brain_server_pb2_grpc  # type: ignore


class BrainServerServicer(brain_server_pb2_grpc.BrainServerServicer):
    def __init__(self, bs_args):
        # Lightweight, no time-consuming IO/initialization
        self._args = bs_args
        self.config = None
        self.ecs_manager = None
        self.executor_manager = None
        self.moo_scheduler = None
        self._ready = False

    async def initialize(self):
        # Heavy logic moved here from original __init__
        bs_args = self._args
        config_path = Path(bs_args.config) if bs_args.config else Path(__file__).parent / "bs_config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        self.config = (
            load_config(config_path)
            .set_prepare_config_id(bs_args.prepare_config_id)
            .set_wun_weight(bs_args.wun_weight)
            .enable_importance_choice(bs_args.importance_choice)
        )

        self.ecs_manager = ECSManager(config=self.config)
        self.executor_manager = ExecutorManager(ecs_manager=self.ecs_manager)

        start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = self.config.logs_dir / start_time
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        logger.add(
            f"{log_dir}/brain_server_debug_{start_time}.log",
            rotation="10 MB",
            retention="10 days",
            enqueue=True,
            level="DEBUG",
        )
        print(f"Loaded configuration: {self.config}")
        self.moo_scheduler = MOOScheduler(config=self.config, ecs_manager=self.ecs_manager)
        self._ready = True
        logger.info("BrainServer initialization completed.")

    def _ensure_ready_or_abort(self, context):
        if not self._ready:
            context.abort(grpc.StatusCode.UNAVAILABLE, "BrainServer is initializing")

    def _trans_prepare_job_id(self, req_job_id: str) -> Optional[str]:
        """
        Convert the requested job_id to the job_id in the prepare phase.
        """
        prep_job_id = self.moo_scheduler.prep_jobs_id[req_job_id]
        if prep_job_id is None:
            logger.error(f"Prep job ID for {req_job_id} not found.")
            return None
        logger.debug(f"Collect mode for job_id: {req_job_id}, using prep_job_id: {prep_job_id}")
        return prep_job_id

    def SubmitJob(self, request, context):
        self._ensure_ready_or_abort(context)
        logger.info(f"BrainServer SubmitJob request, job_id: {request.job_id}")
        job_info = parse_schedule_job(request)
        logger.debug(f"Parsed job info: {job_info}")
        self.moo_scheduler.submit_job(job_info)
        submit_mode = job_info.submit_context.submit_mode
        if submit_mode == SubmitMode.EXECUTE:
            logger.info(f"Job {request.job_id} is in EXECUTE mode, recommending job resources.")
            self.moo_scheduler.recommend_job_resource(request.job_id, self.ecs_manager)
        elif submit_mode == SubmitMode.PREPARE:
            logger.info(f"Job {request.job_id} is in PREPARE mode, preparing job resources.")
            self.moo_scheduler.prepare_job_resource(request.job_id, self.ecs_manager)

        return Result(status="success")

    def RecommendStageSchedule(self, request, context):
        self._ensure_ready_or_abort(context)
        logger.info(
            f"BrainServer RecommendStageSchedule request, job_id: {request.job_id}, stage_id: {request.stage_id}"
        )
        job_id = request.job_id
        submit_mode = self.moo_scheduler.get_job_submit_mode(job_id)
        if submit_mode == SubmitMode.COLLECT:
            job_id = self._trans_prepare_job_id(request.job_id)
            if job_id is None:
                logger.error(f"Failed to find prep job ID for {request.job_id}")
                return ScheduleResult(status="ERROR", schedule_policy=None)
        elif submit_mode != SubmitMode.EXECUTE:
            logger.error(f"Unsupported submit mode: {submit_mode} for job_id: {job_id}")
            return ScheduleResult(status="ERROR", schedule_policy=None)

        stage_schedule_policy = self.moo_scheduler.schedule_stage(
            job_id, request.stage_id, self.executor_manager, self.ecs_manager
        )
        logger.info(f"job_id: {job_id}, stage_id: {request.stage_id}, stage_schedule_policy: {stage_schedule_policy}")
        return ScheduleResult(status="OK", schedule_policy=stage_schedule_policy)

    def UpdateStageToSuccess(self, request, context):
        self._ensure_ready_or_abort(context)
        logger.info(f"BrainServer UpdateStageToSuccess request, job_id: {request.job_id}, stage_id: {request.stage_id}")
        job_id = request.job_id
        stage_id = request.stage_id
        submit_mode = self.moo_scheduler.get_job_submit_mode(job_id)

        # Handle unsupported mode
        if submit_mode == SubmitMode.PREPARE:
            logger.error(f"Unsupported submit mode: {submit_mode} for job_id: {job_id}")
            return Result(status="ERROR")

        # Get update result based on mode
        if submit_mode == SubmitMode.COLLECT:
            job_id = self._trans_prepare_job_id(request.job_id)
            if job_id is None:
                logger.error(f"Failed to find prep job ID for {request.job_id}")
                return Result(status="ERROR")
            jobstate_update_result = self.moo_scheduler.update_job_state_success_stage(job_id, stage_id)
            self.moo_scheduler.jobs_state[job_id].dump(update_stage_id=stage_id)
        elif submit_mode == SubmitMode.EXECUTE:
            logger.info(f"Execute mode for job_id: {job_id}, proceeding with update.")
            operator_metrics = parse_operator_metrics(request)
            jobstate_update_result = self.moo_scheduler.update_job_state_success_stage(
                job_id, stage_id, operator_metrics
            )
            logger.debug(f"JobStateUpdateResult: {jobstate_update_result}")
            # Update recommended resources
            self.moo_scheduler.update_job_resource(
                job_id, self.ecs_manager, jobstate_update_result.exist_stage_op_update_reached_threshold
            )
            self.moo_scheduler.jobs_state[job_id].dump(update_stage_id=stage_id)
        else:
            logger.error(f"Unsupported submit mode: {submit_mode} for job_id: {job_id}")
            return Result(status="ERROR")

        job_state = self.moo_scheduler.jobs_state.get(job_id)
        if job_state is None:
            raise ValueError(f"Job {job_id} not found.")

        # Request resource monitoring
        if self.config.enable_resource_monitor:
            monitor_ecs_instance = self.ecs_manager.get_ecs_instances_by_rr(f"{job_id}:{stage_id}")
            if not monitor_ecs_instance:
                logger.warning(f"No monitor ECS instances found for {job_id}:{stage_id}")
            if self.config.enable_resource_monitor:
                self.ecs_manager.request_resource_monitoring(
                    job_id=job_id,
                    stage_id=stage_id,
                    job_name=job_state.job_info.job_record_name,
                    monitor_ecs_instance=monitor_ecs_instance,
                )

        # Handle stages that need unbinding
        for unbind_stage_id in jobstate_update_result.update_stage_ids:
            logger.info(f"Unbinding resources for job_id: {job_id}, stage_id: {unbind_stage_id}")
            shared_unbind_instance_ids, dedicated_unbind_instance_ids = self.ecs_manager.unbind_stage_resource(
                job_id, unbind_stage_id
            )
            self.executor_manager.unbind_stage_executors(job_id, unbind_stage_id)
            logger.info(f"Job {job_id} stage {unbind_stage_id} unbound shared instances: {shared_unbind_instance_ids}")
            logger.info(
                f"Job {job_id} stage {unbind_stage_id} unbound dedicated instances: {dedicated_unbind_instance_ids}"
            )
            # dedicated move to shared pool
            for instance_id in dedicated_unbind_instance_ids:
                self.ecs_manager.move_from_dedicated_to_shared_pool(instance_id)
            logger.info(f"Job {job_id} stage {unbind_stage_id} dedicated instances moved to shared pool.")
        logger.info(f"Job {job_id} stage {stage_id} unbinding completed.")

        # Handle stages that need to be freed
        for free_stage_id in jobstate_update_result.resource_free_stage_ids:
            if job_state.job_info.can_free_stage(free_stage_id):
                continue
            logger.info(f"Job {job_id} allowing free stage resource for stage {free_stage_id}")
            job_state.job_info.allow_free_stage(free_stage_id)
            # If the previous stage and the updated stage use the same ecs_instance, do not free those instances
            filter_ecs_instance_ids = set(jobstate_update_result.update_stage_ecs_instance_ids.get(stage_id, []))
            if job_state.job_info.root_stage_id == free_stage_id:
                filter_ecs_instance_ids = set()
            logger.info(
                f"Freeing resources for job_id: {job_id}, stage_id: {free_stage_id}, filter_ecs_instance_ids: {filter_ecs_instance_ids}"
            )
            success_allow_free_instance_ids, filter_free_ecs_instance_ids = self.ecs_manager.allow_free_stage_resource(
                job_id, free_stage_id, filter_ecs_instance_ids
            )
            filter_ecs_instance_ids = filter_ecs_instance_ids.union(filter_free_ecs_instance_ids)
            if self.config.enable_resource_monitor:
                logger.info(f"Requesting resource free with monitoring for job_id: {job_id}, stage_id: {free_stage_id}")
                self.ecs_manager.request_free_stage_resource_with_monitoring(
                    job_id, free_stage_id, filter_ecs_instance_ids=filter_ecs_instance_ids
                )
            else:
                logger.info(f"Freeing resources for job_id: {job_id}, stage_id: {free_stage_id}")
                self.ecs_manager.request_free_stage_resource(
                    job_id,
                    free_stage_id,
                    filter_ecs_instance_ids=filter_ecs_instance_ids,
                )
        return Result(status="success")

    def UpdateStageToResolved(self, request, context):
        logger.info(
            f"BrainServer UpdateStageToResolved request, job_id: {request.job_id}, stage_id: {request.stage_id}"
        )
        job_id = request.job_id
        submit_mode = self.moo_scheduler.get_job_submit_mode(job_id)
        match submit_mode:
            case SubmitMode.COLLECT:
                logger.debug(f"Collect mode for job_id: {job_id}, skipping update.")
                return Result(status="success")
            case SubmitMode.EXECUTE:
                logger.info(f"Execute mode for job_id: {job_id}, proceeding with update.")
            case _:
                logger.error(f"Unsupported submit mode: {submit_mode} for job_id: {job_id}")
                return Result(status="ERROR")

        stage_operators: dict[int, StageOperator] = parse_stage_operators(request.operators)
        self.moo_scheduler.update_job_state_resolved_stage(
            job_id,
            request.stage_id,
            stage_operators,
        )

    def RegisterExecutor(self, request: BsRegisterExecutor, context):
        self._ensure_ready_or_abort(context)
        logger.info(f"BrainServer RegisterExecutor request, executor_id: {request.executor_id}")
        success = self.executor_manager.register_executor(request.ecs_instance_id, request.executor_id)
        return Result(status="success" if success else "ERROR")

    def ReallocInstance(self, request, context):
        self._ensure_ready_or_abort(context)
        """
        Reallocate instance: release problematic instance and purchase new instance to start executor.
        Called when collector finds that instance is allocated but executor has not registered for more than 1 minute.
        """
        logger.warning(
            f"BrainServer ReallocInstance request, job_id: {request.job_id}, stage_id: {request.stage_id}, reason: {request.reason}"
        )

        job_id = request.job_id
        stage_id = request.stage_id

        # Check if job exists and is in prepare mode
        submit_mode = self.moo_scheduler.get_job_submit_mode(job_id)
        if submit_mode != SubmitMode.PREPARE:
            logger.error(f"Job {job_id} is not in PREPARE mode, current mode: {submit_mode}, cannot reallocate")
            return Result(status="ERROR")

        raise NotImplementedError("ReallocInstance is not implemented yet.")


def parse_args():
    parser = argparse.ArgumentParser(description="Brain Server")
    parser.add_argument(
        "--config", "-c", type=str, help="Path to configuration file (default: bs_config.json in current directory)"
    )
    parser.add_argument(
        "--prepare_config_id", "-p", type=str, help="Prepare config ID to load from config file", default=None
    )
    parser.add_argument(
        "--wun_weight",
        "-w",
        type=float,
        nargs=2,
        help="Weights for WUN policy, (cost_weight, time_weight) e.g., --wun_weight 0.2 0.8",
        default=None,
    )
    parser.add_argument(
        "--importance_choice",
        "-i",
        action="store_true",
        default=False,
        help="Whether to use importance choice for resource allocation",
    )
    return parser.parse_args()


async def serve():
    args = parse_args()

    options = [
        ("grpc.max_send_message_length", 100 * 1024 * 1024),
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),
        ("grpc.keepalive_time_ms", 10000),
        ("grpc.keepalive_timeout_ms", 5000),
        ("grpc.http2.max_pings_without_data", 0),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.max_connection_idle_ms", 300000),
        ("grpc.max_connection_age_ms", 600000),
        # Increase concurrent processing capability
        ("grpc.max_concurrent_streams", 1000),  # Increase HTTP/2 concurrent streams
        ("grpc.http2.min_time_between_pings_ms", 10000),
        ("grpc.http2.max_ping_strikes", 2),
    ]

    server = grpc.aio.server(options=options)

    servicer = BrainServerServicer(args)
    brain_server_pb2_grpc.add_BrainServerServicer_to_server(servicer, server)

    # Bind both IPv4 and IPv6 simultaneously to avoid IPv6-only listening causing 127.0.0.1 to fail
    ipv4 = server.add_insecure_port("0.0.0.0:60061")
    ipv6 = server.add_insecure_port("[::]:60061")
    if ipv4 == 0 and ipv6 == 0:
        raise RuntimeError("Failed to bind gRPC server to port 60061")

    await server.start()
    print("Async gRPC server started on port 60061")

    # Background initialization
    asyncio.create_task(servicer.initialize())

    await server.wait_for_termination()


if __name__ == "__main__":
    asyncio.run(serve())
