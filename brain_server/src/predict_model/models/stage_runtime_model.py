from predict_model.models.onnx_model import ONNXModel
from predict_model.feature_util.feature_builder import StageRuntimeFeature


class StageRuntimeModel(ONNXModel):
    def __init__(self, n_features=StageRuntimeFeature.FEATURE_LEN):
        super().__init__(n_features=n_features, label_col="stage_runtime", exclude_cols=None)
