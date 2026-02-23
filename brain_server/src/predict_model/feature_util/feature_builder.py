from pathlib import Path

from common.stage_operators import StageOperator, StageOperators
from predict_model.feature_util.op_card_feature import OpCardFeature
from predict_model.feature_util.stage_plan_feature import StagePlanFeature
from predict_model.feature_util.resource_feature import ResourceFeature
from scheduler.common.stage_resource import StageResource
import numpy as np


class StageRuntimeFeature:
    FEATURE_LEN = StagePlanFeature.FEATURE_LEN + ResourceFeature.FEATURE_LEN

    def __init__(self, plan_feature_vector: np.ndarray, resource_feature_vector: np.ndarray):
        self.plan_feature_vector = plan_feature_vector
        self.resource_feature_vector = resource_feature_vector
        self.feature_vector: np.ndarray = np.zeros(StageRuntimeFeature.FEATURE_LEN, dtype=float)

    def encode(self) -> np.ndarray:
        """
        Encodes the stage feature into a numpy array.
        """
        self.feature_vector = np.concatenate(
            (
                self.plan_feature_vector,
                self.resource_feature_vector,
            ),
            axis=0,
        )
        return self.feature_vector

    @property
    def vector(self) -> np.ndarray:
        return self.feature_vector

    @property
    def length(self) -> int:
        assert len(self.feature_vector) == StageRuntimeFeature.FEATURE_LEN, (
            "Feature vector length does not match expected length."
        )
        return StageRuntimeFeature.FEATURE_LEN

    @classmethod
    def get_feature_colnames(cls) -> list[str]:
        return StagePlanFeature.get_feature_colnames() + ResourceFeature.get_feature_colnames()

    def update(self):
        # TODO: Implement feature update logic
        raise NotImplementedError("Update method is not implemented for StageFeature")


class StageRuntimeFeatureBuilder:
    def build_feature(self, stage_ops: StageOperators, stage_resource: StageResource) -> StageRuntimeFeature:
        # Plan feature construction
        # logger.debug(f"Building StageRuntimeFeature for stage with operators: {stage_ops} and resource: {stage_resource}")
        plan_feature_vector: np.ndarray = StagePlanFeature(stage_ops).encode()
        # Resource feature construction
        resource_feature_vector: np.ndarray = ResourceFeature(stage_resource).encode()
        return StageRuntimeFeature(
            plan_feature_vector=plan_feature_vector,
            resource_feature_vector=resource_feature_vector,
        )


class OpCardFeatureBuilder:
    def __init__(self, word2vec_model_path: Path, tokenizer_path: Path):
        self.word2vec_model_path = word2vec_model_path
        self.tokenizer_path = tokenizer_path

    def build_feature(self, stage_operator: StageOperator, sub_tree_plan: StageOperators) -> OpCardFeature:
        # Plan feature construction
        return OpCardFeature(
            stage_operator=stage_operator,
            word2vec_model_path=self.word2vec_model_path,
            tokenizer_path=self.tokenizer_path,
            sub_tree_plan=sub_tree_plan,
        )
