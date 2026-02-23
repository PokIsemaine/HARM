from loguru import logger
import numpy as np

from common.stage_operators import StageOperators
from predict_model.feature_util.feature_sepc import OP_TYPE_ID


class OPStructFeature:
    FEATURE_LEN = 2  # num_rows_weights + op_type_weights

    def __init__(self, stage_ops: StageOperators):
        self.stage_operators = stage_ops
        self.root_op_id = stage_ops.root_op_id
        self.num_rows_weights = dict[int, float]()
        self.op_type_weights = dict[int, float]()

        self.feature_vector: np.ndarray

    @classmethod
    def get_feature_colnames(cls) -> list[str]:
        """
        Returns the feature column names for the operator structure features.
        """
        return [
            "num_rows_weights",
            "op_type_weights",
        ]

    def _encode_weight_num_rows(self, current_op_id: int, height: int = 1):
        current_op = self.stage_operators.get_operator(current_op_id)
        if current_op is None:
            raise ValueError(f"Operator with ID {current_op_id} not found in stage operators.")
        base_weight = current_op.predict_output_rows
        if base_weight is None:
            logger.warning(f"Operator {current_op_id} has no predicted output rows, using 0 as base weight.")
            base_weight = 0.0
        children = self.stage_operators.get_children_operators(current_op_id)
        if children is None:
            logger.warning(f"Operator {current_op_id} has no children, using 0 as child weight.")
            children = []
        child_weights = [
            self._encode_weight_num_rows(child_stage_op.current_op_id, height + 1) for child_stage_op in children
        ]
        total_weight = base_weight + sum(child_weights)
        self.num_rows_weights[current_op_id] = total_weight
        return total_weight

    def _encode_weight_op_type(self, current_op_id: int, height: int = 1):
        current_op = self.stage_operators.get_operator(current_op_id)
        if current_op is None:
            raise ValueError(f"Operator with ID {current_op_id} not found in stage operators.")
        op_type_id = OP_TYPE_ID[current_op.operator_type]
        if op_type_id is None:
            raise ValueError(f"Unknown operator type: {current_op.operator_type}")
        base_weight = op_type_id
        if base_weight is None:
            logger.warning(f"Operator {current_op_id} has no predicted output rows, using 0 as base weight.")
            base_weight = 0.0
        children = self.stage_operators.get_children_operators(current_op_id)
        if children is None:
            logger.warning(f"Operator {current_op_id} has no children, using 0 as child weight.")
            children = []
        child_weights = [
            self._encode_weight_op_type(child_stage_op.current_op_id, height + 1) for child_stage_op in children
        ]
        total_weight = base_weight + sum(child_weights)
        self.op_type_weights[current_op_id] = total_weight
        return total_weight

    def encode(self):
        """
        Returns a feature vector based on the stage structure.
        """

        self._encode_weight_num_rows(self.root_op_id)
        self._encode_weight_op_type(self.root_op_id)

    def get_op_feature_vector(self, current_op_id: int) -> np.ndarray:
        """
        Returns the feature vector for a specific operator.
        """
        if current_op_id not in self.num_rows_weights:
            raise ValueError(f"Operator {current_op_id} not found in num_rows_weights.")
        if current_op_id not in self.op_type_weights:
            raise ValueError(f"Operator {current_op_id} not found in op_type_weights.")

        return np.array(
            [
                self.num_rows_weights[current_op_id],
                self.op_type_weights[current_op_id],
            ],
            dtype=float,
        )
