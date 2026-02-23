from pathlib import Path
from typing import Any

from loguru import logger


from common.stage_operators import StageOperator, StageOperators
from predict_model.feature_util.feature_sepc import (
    OP_BASE_FEATURES,
    OP_TYPE_FEATURES,
    OP_TYPE_FEATURES_LEN,
    OP_TYPE_ID,
    OP_TYPE_START_IDX,
    EncodingType,
    FeatureSpec,
)
from predict_model.feature_util.op_struct_feature import OPStructFeature
from predict_model.word2vec.word2vec import Word2VecModule
import numpy as np


class OpCardFeature:
    """
    OP features + OPStruct features with current op node as root
    """

    FEATURE_LEN = OP_TYPE_FEATURES_LEN + len(OP_BASE_FEATURES) + len(OP_TYPE_FEATURES) * OPStructFeature.FEATURE_LEN

    def __init__(
        self,
        stage_operator: StageOperator,
        word2vec_model_path: Path,
        tokenizer_path: Path,
        sub_tree_plan: StageOperators,
    ):
        self.stage_operator = stage_operator
        self.feature_vector = np.zeros(OpCardFeature.FEATURE_LEN, dtype=float)
        self.curr_idx = 0
        self.word2vec_model = Word2VecModule(word2vec_model_path, tokenizer_path)
        # logger.debug(f"Initialized OpCardFeature with sub_tree_plan: {sub_tree_plan}")
        self.sub_tree_plan = sub_tree_plan
        self.op_struct_features = OPStructFeature(sub_tree_plan)

    @classmethod
    def get_feature_colnames(cls) -> list[str]:
        op_type_features = []
        for op, features in OP_TYPE_FEATURES.items():
            for feature_name, feature_spec in features.items():
                if feature_spec.length > 1:
                    op_type_features.extend([f"{op}_{feature_name}_{i}" for i in range(feature_spec.length)])
                else:
                    op_type_features.append(f"{op}_{feature_name}")
        op_struct_features = [
            f"{op}_{feat}" for op in OP_TYPE_FEATURES for feat in OPStructFeature.get_feature_colnames()
        ]
        return op_type_features + list(OP_BASE_FEATURES) + op_struct_features

    def __repr__(self):
        op_type_len = OP_TYPE_FEATURES_LEN
        base_len = len(OP_BASE_FEATURES)

        op_type_features = self.feature_vector[:op_type_len]
        base_features = self.feature_vector[op_type_len : op_type_len + base_len]
        op_struct_features = self.feature_vector[op_type_len + base_len :]

        return (
            f"OpCardFeature(operator_type={self.stage_operator.operator_type}, "
            f"op_type_features={op_type_features}, "
            f"base_features={base_features}, "
            f"op_struct_features={op_struct_features})"
        )

    @property
    def vector(self) -> np.ndarray:
        return self.feature_vector

    def encode(self) -> np.ndarray:
        # logger.debug("****************OperatorCardFeature encode****************")
        operator_type = self.stage_operator.operator_type
        self.curr_idx = OP_TYPE_START_IDX[operator_type]
        feature_specs = OP_TYPE_FEATURES[operator_type]
        match operator_type:
            case "ShuffleWriterExec":
                self.encode_shuffle_writer(self.stage_operator, feature_specs)
            case "AggregateExec":
                self.encode_aggregate(self.stage_operator, feature_specs)
            case "CoalesceBatchesExec":
                self.encode_coalesce_batches(self.stage_operator, feature_specs)
            case "FilterExec":
                self.encode_filter(self.stage_operator, feature_specs)
            case "ParquetExec":
                self.encode_parquet(self.stage_operator, feature_specs)
            case "SortExec":
                self.encode_sort(self.stage_operator, feature_specs)
            case "ProjectionExec":
                self.encode_projection(self.stage_operator, feature_specs)
            case "ShuffleReaderExec":
                self.encode_shuffle_reader(self.stage_operator, feature_specs)
            case "UnresolvedShuffleExec":
                self.encode_unresolved_shuffle(self.stage_operator, feature_specs)
            case "GlobalLimitExec":
                self.encode_global_limit(self.stage_operator, feature_specs)
            case "CoalescePartitionsExec":
                self.encode_coalesce_partitions(self.stage_operator, feature_specs)
            case "SortPreservingMergeExec":
                self.encode_sort_preserving_merge(self.stage_operator, feature_specs)
            case "HashJoinExec":
                self.encode_hash_join(self.stage_operator, feature_specs)
            case "NestedLoopJoinExec":
                self.encode_nested_loop_join(self.stage_operator, feature_specs)
            case "UnionExec":
                self.encode_union(self.stage_operator, feature_specs)
            case "WindowAggExec":
                self.encode_window_agg(self.stage_operator, feature_specs)
            case "InterleaveExec":
                self.encode_interleave(self.stage_operator, feature_specs)
            case "BoundedWindowAggExec":
                self.encode_bounded_window_agg(self.stage_operator, feature_specs)
            case "CrossJoinExec":
                self.encode_cross_join(self.stage_operator, feature_specs)
            case _:
                raise NotImplementedError(f"Feature encoding for {operator_type} is not implemented.")

        self.curr_idx = OP_TYPE_FEATURES_LEN
        self.encode_base_features(self.stage_operator)

        self.op_struct_features.encode()
        for op_id, op in self.sub_tree_plan.op_dict.items():
            operator_type = op.operator_type
            if operator_type not in OP_TYPE_FEATURES:
                raise NotImplementedError(f"Feature encoding for {operator_type} is not implemented.")
            self.curr_idx = (
                OP_TYPE_FEATURES_LEN + len(OP_BASE_FEATURES) + OP_TYPE_ID[operator_type] * OPStructFeature.FEATURE_LEN
            )
            op_struct_feature = self.op_struct_features.get_op_feature_vector(op_id)
            # logger.debug(f"op: {operator_type}, op_struct_feature: {op_struct_feature}")
            self.feature_vector[self.curr_idx : self.curr_idx + OPStructFeature.FEATURE_LEN] = op_struct_feature

        # logger.debug(f"Encoded OpCardFeature: {self}")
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
        # logger.debug(
        #     f"_encoding feature: {feature_spec.description}, value: {feature_value}, start_idx: {start_idx}, "
        #     f"encoding_type: {feature_spec.encoding_type}"
        # )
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
            case EncodingType.BOOLEAN:
                # Boolean encoding as 0 or 1
                self.feature_vector[idx] = 1.0 if feature_value else 0.0
                idx += 1

            case EncodingType.NUMERIC | EncodingType.PRECISION:
                if feature_spec.is_sum:
                    self.feature_vector[idx] += float(feature_value) if feature_value is not None else 0.0
                else:
                    self.feature_vector[idx] = float(feature_value) if feature_value is not None else 0.0
                idx += 1

            case EncodingType.ONE_HOT:
                # One-hot encoding
                if feature_spec.values is None:
                    raise ValueError("One-hot encoding requires predefined values.")
                if feature_value is not None and feature_value in feature_spec.values:
                    value_idx = feature_spec.values.index(feature_value)
                    self.feature_vector[idx + value_idx] = 1.0
                idx += feature_spec.length

            case EncodingType.CATEGORICAL:
                # Categorical encoding as category index
                if feature_spec.values is None:
                    raise ValueError("One-hot encoding requires predefined values.")
                if feature_value is not None and feature_spec.values:
                    if feature_value in feature_spec.values:
                        value_idx = feature_spec.values.index(feature_value)
                        self.feature_vector[idx] = value_idx + 1  # +1 to avoid conflict with default value 0
                idx += 1

            case EncodingType.WORD2VEC:
                # Word2Vec encoding
                if feature_value:
                    word_vec = self.word2vec_model.get_vector(feature_value)
                    # Ensure vector length does not exceed specified length
                    vec_len = min(len(word_vec), feature_spec.length)
                    self.feature_vector[idx : idx + vec_len] = word_vec[:vec_len]
                idx += feature_spec.length
            case _:
                raise NotImplementedError(f"Feature encoding for {feature_spec.encoding_type} is not implemented.")

        # logger.debug(f"_encode_feature result: {self.feature_vector}")
        return idx

    def encode_shuffle_writer(self, stage_operator: StageOperator, feature_specs):
        # Encode output partitioning feature
        feature_spec = feature_specs["shuffle_writer_output_partitioning"]
        feature_value = stage_operator.shuffle_writer_output_partitioning != "None"
        self.curr_idx = self._encode_feature(feature_value, feature_spec, self.curr_idx)

    def encode_shuffle_reader(self, stage_operator: StageOperator, feature_specs):
        # Encode partition count
        feature_spec = feature_specs["shuffle_reader_partitions"]
        self.curr_idx = self._encode_feature(stage_operator.shuffle_reader_partitions, feature_spec, self.curr_idx)

    def encode_aggregate(self, stage_operator: StageOperator, feature_specs):
        # Encode aggregation mode
        agg_mode_spec = feature_specs["agg_mode"]
        self.curr_idx = self._encode_feature(stage_operator.agg_mode, agg_mode_spec, self.curr_idx)
        # Encode grouping expression
        agg_gby_spec = feature_specs["agg_gby"]
        self.curr_idx = self._encode_feature(stage_operator.agg_gby, agg_gby_spec, self.curr_idx)
        # Encode aggregation expression
        agg_aggr_spec = feature_specs["agg_aggr"]
        self.curr_idx = self._encode_feature(stage_operator.agg_aggr, agg_aggr_spec, self.curr_idx)
        # Encode aggregation limit
        agg_limit_spec = feature_specs["agg_limit"]
        self.curr_idx = self._encode_feature(stage_operator.agg_limit, agg_limit_spec, self.curr_idx)
        # Encode input order mode
        agg_order_spec = feature_specs["agg_input_order_mode"]
        self.curr_idx = self._encode_feature(stage_operator.agg_input_order_mode, agg_order_spec, self.curr_idx)

    def encode_coalesce_batches(self, stage_operator: StageOperator, feature_specs):
        # Encode target batch size
        batch_size_spec = feature_specs["coalesce_batch_target_batch_size"]
        self.curr_idx = self._encode_feature(
            stage_operator.coalesce_batch_target_batch_size, batch_size_spec, self.curr_idx
        )
        # Encode batch fetch count
        batch_fetch_spec = feature_specs["coalesce_batch_fetch"]
        self.curr_idx = self._encode_feature(stage_operator.coalesce_batch_fetch, batch_fetch_spec, self.curr_idx)

    def encode_filter(self, stage_operator: StageOperator, feature_specs):
        # Encode filter expression
        filter_spec = feature_specs["filter_predicate"]
        self.curr_idx = self._encode_feature(stage_operator.filter_predicate, filter_spec, self.curr_idx)

    def encode_parquet(self, stage_operator: StageOperator, feature_specs):
        parquet_base_config_spec = feature_specs["parquet_base_config"]
        parquet_predicate_spec = feature_specs["parquet_predicate"]
        parquet_prunning_predicate_spec = feature_specs["parquet_prunning_predicate"]
        self.curr_idx = self._encode_feature(
            stage_operator.parquet_base_config, parquet_base_config_spec, self.curr_idx
        )
        self.curr_idx = self._encode_feature(stage_operator.parquet_predicate, parquet_predicate_spec, self.curr_idx)
        self.curr_idx = self._encode_feature(
            stage_operator.parquet_prunning_predicate, parquet_prunning_predicate_spec, self.curr_idx
        )

    def encode_sort(self, stage_operator: StageOperator, feature_specs):
        # Encode Top-K fetch count
        topk_spec = feature_specs["topk_fetch"]
        self.curr_idx = self._encode_feature(stage_operator.topk_fetch, topk_spec, self.curr_idx)

        # Encode sort expression (skip for now, implement later)
        sort_expr_spec = feature_specs["sort_expr"]
        self.curr_idx += sort_expr_spec.length  # Skip for now

        # Encode preserve partitioning
        preserve_spec = feature_specs["preserve_partitioning"]
        self.curr_idx = self._encode_feature(stage_operator.preserve_partitioning, preserve_spec, self.curr_idx)

    def encode_projection(self, stage_operator: StageOperator, feature_specs):
        # Encode projection expression
        proj_spec = feature_specs["projection_expr"]
        self.curr_idx = self._encode_feature(stage_operator.projection_expr, proj_spec, self.curr_idx)

    def encode_unresolved_shuffle(self, stage_operator: StageOperator, feature_specs):
        # logger.warning(
        #     "UnresolvedShuffleExec does not have specific features to encode. "
        #     "This is a placeholder for future implementation."
        # )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_global_limit(self, stage_operator: StageOperator, feature_specs):
        self.curr_idx = self._encode_feature(
            stage_operator.global_limit_skip, feature_specs["global_limit_skip"], self.curr_idx
        )
        self.curr_idx = self._encode_feature(
            stage_operator.global_limit_fetch, feature_specs["global_limit_fetch"], self.curr_idx
        )

    def encode_coalesce_partitions(self, stage_operator: StageOperator, feature_specs):
        # logger.warning(
        #     "CoalescePartitionsExec does not have specific features to encode. "
        #     "This is a placeholder for future implementation."
        # )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_sort_preserving_merge(self, stage_operator: StageOperator, feature_specs):
        # Encode SortPreservingMerge fetch count
        sort_preserving_merge_fetch_spec = feature_specs["sort_preserving_merge_fetch"]
        self.curr_idx = self._encode_feature(
            stage_operator.sort_preserving_merge_fetch, sort_preserving_merge_fetch_spec, self.curr_idx
        )

    def encode_hash_join(self, stage_operator: StageOperator, feature_specs):
        hj_mode_spec = feature_specs["hj_mode"]
        self.curr_idx = self._encode_feature(stage_operator.hj_mode, hj_mode_spec, self.curr_idx)
        hj_join_type_spec = feature_specs["hj_join_type"]
        self.curr_idx = self._encode_feature(stage_operator.hj_join_type, hj_join_type_spec, self.curr_idx)
        hj_on_spec = feature_specs["hj_on"]
        self.curr_idx = self._encode_feature(stage_operator.hj_on, hj_on_spec, self.curr_idx)
        hj_filter_spec = feature_specs["hj_filter"]
        self.curr_idx = self._encode_feature(stage_operator.hj_filter, hj_filter_spec, self.curr_idx)
        hj_projections_spec = feature_specs["hj_projections"]
        self.curr_idx = self._encode_feature(stage_operator.hj_projections, hj_projections_spec, self.curr_idx)

    def encode_nested_loop_join(self, stage_operator: StageOperator, feature_specs):
        nlj_join_type_spec = feature_specs["nlj_join_type"]
        self.curr_idx = self._encode_feature(stage_operator.nlj_join_type, nlj_join_type_spec, self.curr_idx)
        nlj_filter_spec = feature_specs["nlj_filter"]
        self.curr_idx = self._encode_feature(stage_operator.nlj_filter, nlj_filter_spec, self.curr_idx)
        nlj_projections_spec = feature_specs["nlj_projections"]
        self.curr_idx = self._encode_feature(stage_operator.nlj_projections, nlj_projections_spec, self.curr_idx)

    def encode_union(self, stage_operator: StageOperator, feature_specs):
        logger.warning(
            "UnionExec does not have specific features to encode. This is a placeholder for future implementation."
        )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_window_agg(self, stage_operator: StageOperator, feature_specs):
        logger.warning(
            "WindowAggExec does not have specific features to encode. This is a placeholder for future implementation."
        )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_interleave(self, stage_operator: StageOperator, feature_specs):
        logger.warning(
            "InterleaveExec does not have specific features to encode. This is a placeholder for future implementation."
        )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_bounded_window_agg(self, stage_operator: StageOperator, feature_specs):
        logger.warning(
            "BoundedWindowAggExec does not have specific features to encode. "
            "This is a placeholder for future implementation."
        )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())

    def encode_cross_join(self, stage_operator: StageOperator, feature_specs):
        logger.warning(
            "CrossJoinExec does not have specific features to encode. This is a placeholder for future implementation."
        )
        self.curr_idx += sum(spec.length for spec in feature_specs.values())
