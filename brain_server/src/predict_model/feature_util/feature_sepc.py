from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional
from loguru import logger

from predict_model.word2vec.word2vec import Word2VecModule


class EncodingType(Enum):
    """Feature encoding type enumeration"""

    BOOLEAN = auto()  # Boolean encoding (0/1)
    NUMERIC = auto()  # Numeric encoding
    CATEGORICAL = auto()  # Categorical encoding (for limited discrete values)
    ONE_HOT = auto()  # One-hot encoding
    WORD2VEC = auto()  # Word2Vec encoding
    PRECISION = auto()  # Precision type special encoding (Exact/Absent/Inexact)


@dataclass
class FeatureSpec:
    """Feature specification class, defines encoding method, length and other attributes"""

    encoding_type: EncodingType
    length: int = 1
    description: str = ""
    values: Optional[list[str]] = None  # Used for ONE_HOT and CATEGORICAL types
    is_sum: bool = False  # Whether to sum feature values
    is_max: bool = False  # Whether to take max of feature values
    auto_length: bool = True  # Whether to automatically calculate feature length

    def __post_init__(self):
        """
        Automatically calculate feature length after initialization (if enabled)
        """
        if not self.auto_length:
            # If auto calculation is disabled or length is explicitly specified
            if self.length is None:
                self.length = 1  # Default length is 1
            return

        # Automatically calculate length based on encoding type
        match self.encoding_type:
            case EncodingType.BOOLEAN | EncodingType.NUMERIC | EncodingType.CATEGORICAL | EncodingType.PRECISION:
                # These types default to 1 slot
                self.length = 1

            case EncodingType.ONE_HOT:
                # ONE_HOT encoding length equals the number of possible values
                if self.values:
                    self.length = len(self.values)
                else:
                    self.length = 1  # If no values provided, default length is 1
            case EncodingType.WORD2VEC:
                # WORD2VEC defaults to model's vector length
                self.length = Word2VecModule.VEC_SIZE

            case _:
                # Unknown encoding type defaults to length 1
                logger.warning(f"Unknown encoding type {self.encoding_type}, defaulting length to 1.")
                self.length = 1


OP_BASE_FEATURES = {
    "exact": FeatureSpec(EncodingType.PRECISION, 1, "Precision identifier"),
    "stat_num_rows": FeatureSpec(EncodingType.NUMERIC, 1, "Statistical row count", is_sum=True),
    "stat_total_byte_size": FeatureSpec(EncodingType.NUMERIC, 1, "Statistical total byte size", is_sum=True),
    "count": FeatureSpec(EncodingType.NUMERIC, 1, "Count", is_sum=True),
}


OP_TYPE_FEATURES: dict[str, dict[str, FeatureSpec]] = {
    "ShuffleWriterExec": {"shuffle_writer_output_partitioning": FeatureSpec(EncodingType.BOOLEAN, 1, "Has output partitioning")},
    "AggregateExec": {
        "agg_mode": FeatureSpec(
            EncodingType.ONE_HOT,
            description="Aggregation mode",
            values=["Partial", "Final", "FinalPartitioned", "Single", "SinglePartitioned"],
        ),
        "agg_gby": FeatureSpec(EncodingType.WORD2VEC, description="Grouping expression"),
        "agg_aggr": FeatureSpec(EncodingType.WORD2VEC, description="Aggregation expression"),
        "agg_limit": FeatureSpec(EncodingType.NUMERIC, description="Aggregation limit"),
        "agg_input_order_mode": FeatureSpec(
            EncodingType.ONE_HOT, description="Input order mode", values=["Linear", "Sorted"]
        ),
    },
    "CoalesceBatchesExec": {
        "coalesce_batch_target_batch_size": FeatureSpec(EncodingType.NUMERIC, description="Target batch size"),
        "coalesce_batch_fetch": FeatureSpec(EncodingType.NUMERIC, description="Batch fetch count"),
    },
    "FilterExec": {"filter_predicate": FeatureSpec(EncodingType.WORD2VEC, description="Filter expression")},
    "ParquetExec": {
        "parquet_base_config": FeatureSpec(EncodingType.WORD2VEC, description="Parquet base config"),
        "parquet_predicate": FeatureSpec(EncodingType.WORD2VEC, description="Parquet predicate"),
        "parquet_prunning_predicate": FeatureSpec(EncodingType.WORD2VEC, description="Parquet pruning predicate"),
    },
    "SortExec": {
        "topk_fetch": FeatureSpec(EncodingType.NUMERIC, description="Top-K fetch count"),
        "sort_expr": FeatureSpec(EncodingType.WORD2VEC, description="Sort expression"),
        "preserve_partitioning": FeatureSpec(EncodingType.BOOLEAN, description="Preserve partitioning"),
    },
    "ProjectionExec": {"projection_expr": FeatureSpec(EncodingType.WORD2VEC, description="Projection expression")},
    "ShuffleReaderExec": {"shuffle_reader_partitions": FeatureSpec(EncodingType.NUMERIC, description="Reader partition count")},
    "UnresolvedShuffleExec": {},
    "GlobalLimitExec": {
        "global_limit_skip": FeatureSpec(EncodingType.NUMERIC, description="GlobalLimit skip count"),
        "global_limit_fetch": FeatureSpec(EncodingType.NUMERIC, description="GlobalLimit fetch count"),
    },
    "CoalescePartitionsExec": {},
    "SortPreservingMergeExec": {
        "sort_preserving_merge_fetch": FeatureSpec(EncodingType.NUMERIC, description="SortPreservingMerge fetch count")
    },
    "HashJoinExec": {
        "hj_mode": FeatureSpec(
            EncodingType.ONE_HOT,
            description="Hash join mode",
            values=["Partitioned", "CollectLeft", "Auto"],
        ),
        "hj_join_type": FeatureSpec(
            EncodingType.ONE_HOT,
            description="Hash join type",
            values=["Inner", "Left", "Right", "Full", "LeftSemi", "LeftAnti", "RightSemi", "RightAnti", "LeftMark"],
        ),
        "hj_on": FeatureSpec(EncodingType.WORD2VEC, description="Join condition"),
        "hj_filter": FeatureSpec(EncodingType.WORD2VEC, description="Join filter"),
        "hj_projections": FeatureSpec(EncodingType.WORD2VEC, description="Join projections"),
    },
    "NestedLoopJoinExec": {
        "nlj_join_type": FeatureSpec(
            EncodingType.ONE_HOT,
            description="Nested loop join type",
            values=["Inner", "Left", "Right", "Full", "LeftSemi", "LeftAnti", "RightSemi", "RightAnti", "LeftMark"],
        ),
        "nlj_filter": FeatureSpec(EncodingType.WORD2VEC, description="Join filter"),
        "nlj_projections": FeatureSpec(EncodingType.WORD2VEC, description="Join projections"),
    },
    "WindowAggExec": {},
    "InterleaveExec": {},
    "UnionExec": {},
    "BoundedWindowAggExec": {},
    "CrossJoinExec": {},
}

OP_TYPE_ID = {op_type: idx for idx, op_type in enumerate(OP_TYPE_FEATURES.keys())}
OP_TYPE_FEATURES_LEN = sum(
    feature_spec.length for features in OP_TYPE_FEATURES.values() for feature_spec in features.values()
)


def compute_op_type_start_idx() -> dict[str, int]:
    """
    Calculate starting index for each operator type
    """
    start_idx = 0
    op_type_start_idx = {}
    for op_type, features in OP_TYPE_FEATURES.items():
        op_type_start_idx[op_type] = start_idx
        start_idx += sum(feature_spec.length for feature_spec in features.values())
    return op_type_start_idx


OP_TYPE_START_IDX = compute_op_type_start_idx()
