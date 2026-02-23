from predict_model.models.onnx_model import ONNXModel
from predict_model.feature_util.op_card_feature import OpCardFeature


class OpCardModel(ONNXModel):
    def __init__(self, label_col: str = "output_rows"):
        super().__init__(n_features=OpCardFeature.FEATURE_LEN, label_col=label_col)
