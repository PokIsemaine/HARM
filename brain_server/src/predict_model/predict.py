from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger


from common.bs_config import BSConfig
from common.stage_info import StageInfo
from predict_model.feature_util.feature_builder import StageRuntimeFeatureBuilder
from predict_model.model_manager import get_model_manager
from predict_model.models.stage_runtime_model import StageRuntimeModel
from scheduler.common.stage_resource import StageResource
from scheduler.moo_scheduler.moo_scheduler import ScheduleJobState


@dataclass
class JobPredictResult:
    job_predict_time_ms: float
    job_predict_cost: float
    stage_predict_execution_time: dict[int, float]  # stage_id -> stage execution time in ms
    stage_predict_start_times: dict[int, int]  # stage_id -> stage start times in ms, relative to request_timestamp


class PredictModel:
    def __init__(self, config: BSConfig, history_path: Optional[Path] = None):
        """
        Initialize prediction model. If model_path is given, can load existing model.
        """
        self.config = config
        self.stage_predict_model: Optional[StageRuntimeModel] = None
        if not self.config.enable_mock_predict and self.config.model_dir:
            try:
                # Use global model manager
                model_manager = get_model_manager()
                if not model_manager.is_loaded():
                    logger.info(f"Initializing model manager, loading model directory: {self.config.model_dir}")
                    model_manager.initialize(Path(self.config.model_dir))
                self.stage_predict_model = model_manager.get_stage_runtime_model()
            except Exception as e:
                logger.error(f"Failed to get model: {e}")
        self.history_data = self._load_history(history_path) if history_path else None

    def predict(self, job_state: ScheduleJobState) -> JobPredictResult:
        if self.history_data:
            history_predict_result = self._history_based_predict(job_state)
            if history_predict_result:
                return history_predict_result
        """
        1. Feature Builder: Extract features from job_info.
        2. Model prediction: Feed features to self.model for prediction.
        3. Return JobPredictResult.
        """
        # TODO Parallel processing
        if self.stage_predict_model is None:
            raise RuntimeError("StagePredictModel is not initialized.")
        if not job_state.job_info.stages:
            raise ValueError("JobInfo has no stages to predict.")
        for stage_id, stage in job_state.job_info.stages.items():
            stage_resource = job_state.recommend_resource.get(stage_id, None)
            if stage_resource is None:
                raise ValueError(f"Stage {stage_id} has no recommended resource for prediction.")
            feature_vector = (
                StageRuntimeFeatureBuilder()
                .build_feature(
                    stage_ops=stage.operators,
                    stage_resource=job_state.recommend_resource[stage_id],
                )
                .encode()
            )

            if job_state.job_info.is_success_stage(stage_id):
                # logger.warning(f"Stage {stage_id} already succeeded, skipping prediction.")
                continue

            stage_predict_execution_time = self.stage_predict_model.predict(feature_vector)
            job_state.stage_predict_execution_time[stage_id] = stage_predict_execution_time[0]

        job_predict_latency, job_predict_runtime, job_predict_cost = job_state.estimate()

        return JobPredictResult(
            job_predict_time_ms=job_predict_latency,
            job_predict_cost=job_predict_cost,
            stage_predict_execution_time=job_state.stage_predict_execution_time,
            stage_predict_start_times=job_state.stage_predict_start_times,
        )

    def stage_predict(self, stage_info: StageInfo, stage_resource: StageResource) -> float:
        if self.stage_predict_model is None:
            raise RuntimeError("StagePredictModel is not initialized.")
        feature_vector = (
            StageRuntimeFeatureBuilder()
            .build_feature(
                stage_ops=stage_info.operators,
                stage_resource=stage_resource,
            )
            .encode()
        )
        stage_predict_execution_time = self.stage_predict_model.predict(feature_vector)
        return stage_predict_execution_time[0]

    def _history_based_predict(self, job_state: ScheduleJobState) -> JobPredictResult:
        """
        Predict based on historical data
        """
        raise NotImplementedError("History-based prediction is not implemented yet.")

    def _load_history(self, history_path: Path):
        pass
