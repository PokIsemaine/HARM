from typing import Any

from loguru import logger


from common.stage_operators import StageOperator, StageOperators
from predict_model.feature_util.op_struct_feature import OPStructFeature
from predict_model.feature_util.feature_sepc import (
    OP_BASE_FEATURES,
    OP_TYPE_FEATURES,
    OP_TYPE_ID,
    EncodingType,
    FeatureSpec,
)
import numpy as np


class StagePlanFeature:
    """
    Used for predicting stage execution time, one component of StageRuntimeFeature
    Feature format: [OP type count]<OP_BASE_FEATURES + OP_STRUCT_FEATURES>, concatenated by op_id
    """

    FEATURE_LEN = len(OP_TYPE_FEATURES) * (len(OP_BASE_FEATURES) + OPStructFeature.FEATURE_LEN)

    def __init__(self, stage_ops: StageOperators):
        self.stage_operators = stage_ops
        self.op_struct_features: OPStructFeature = OPStructFeature(stage_ops)
        self.feature_vector = np.zeros(StagePlanFeature.FEATURE_LEN, dtype=float)
        self.curr_idx = 0

    @property
    def vector(self) -> np.ndarray:
        return self.feature_vector

    @classmethod
    def get_feature_colnames(cls) -> list[str]:
        """Get feature column name list"""
        return [
            f"{op_name}_{feature}"
            for op_name in OP_TYPE_FEATURES.keys()
            for feature in list(OP_BASE_FEATURES.keys()) + OPStructFeature.get_feature_colnames()
        ]

    def encode(self) -> np.ndarray:
        self.op_struct_features.encode()
        for op_id, op in self.stage_operators.op_dict.items():
            operator_type = op.operator_type
            if operator_type not in OP_TYPE_FEATURES:
                raise NotImplementedError(f"Feature encoding for {operator_type} is not implemented.")
            self.curr_idx = OP_TYPE_ID[operator_type] * (len(OP_BASE_FEATURES) + OPStructFeature.FEATURE_LEN)
            self.encode_base_features(op)
            op_struct_feature = self.op_struct_features.get_op_feature_vector(op_id)
            self.feature_vector[self.curr_idx : self.curr_idx + OPStructFeature.FEATURE_LEN] = op_struct_feature
        return self.feature_vector

    def encode_base_features(self, plan_node: StageOperator) -> int:
        """
        Encode base features: precision type, row count and byte size
        """
        # Calculate composite precision value (can be used as precision metric)
        precision_value = plan_node.stat_num_rows_exact + plan_node.stat_total_byte_size_exact

        self.curr_idx = self._encode_feature(precision_value, OP_BASE_FEATURES["exact"], self.curr_idx)
        self.curr_idx = self._encode_feature(plan_node.stat_num_rows, OP_BASE_FEATURES["stat_num_rows"], self.curr_idx)
        self.curr_idx = self._encode_feature(
            plan_node.stat_total_byte_size, OP_BASE_FEATURES["stat_total_byte_size"], self.curr_idx
        )
        self.curr_idx = self._encode_feature(1, OP_BASE_FEATURES["count"], self.curr_idx)
        return self.curr_idx

    def _encode_feature(self, feature_value: Any, feature_spec: FeatureSpec, start_idx: int) -> int:
        """
        Encode a single feature according to feature specification

        Args:
            feature_value: Feature value
            feature_spec: Feature specification
            start_idx: Starting index of feature in the vector

        Returns:
            Next available index in the vector after feature encoding
        """
        idx = start_idx
        match feature_spec.encoding_type:
            case EncodingType.NUMERIC:
                if feature_spec.is_sum:
                    self.feature_vector[idx] += float(feature_value) if feature_value is not None else 0.0
                else:
                    self.feature_vector[idx] = float(feature_value) if feature_value is not None else 0.0
            case EncodingType.PRECISION:
                if feature_spec.is_max:
                    self.feature_vector[idx] = max(self.feature_vector[idx], float(feature_value))
                else:
                    self.feature_vector[idx] = float(feature_value) if feature_value is not None else 0.0
            case _:
                raise NotImplementedError(f"Feature encoding for {feature_spec.encoding_type} is not implemented.")

        idx += 1
        return idx

    def __repr__(self):
        feature_names = self.get_feature_colnames()
        # Only show non-zero features to avoid output being too long
        non_zero_pairs = [(name, value) for name, value in zip(feature_names, self.feature_vector) if value != 0]

        if len(non_zero_pairs) <= 5:
            features_str = ", ".join([f"{name}={value:.2f}" for name, value in non_zero_pairs])
        else:
            # Show first 5 non-zero features
            features_str = ", ".join([f"{name}={value:.2f}" for name, value in non_zero_pairs[:5]])
            features_str += f", ...({len(non_zero_pairs) - 5} more)"

        return (
            f"StagePlanFeature({self.feature_vector}\n,{features_str})"
            if non_zero_pairs
            else "StagePlanFeature(all_zeros)"
        )
