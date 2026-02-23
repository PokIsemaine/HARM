from dataclasses import dataclass
from typing import Optional

from loguru import logger


@dataclass
class OperatorMetric:
    operator_id: int = 0
    output_rows: int = 0

    def __repr__(self):
        return f"OperatorMetric(operator_id={self.operator_id}, output_rows={self.output_rows})"


def parse_operator_metrics(request) -> dict[int, OperatorMetric]:
    """
    Parse OperatorMetric
    """
    operator_metrics = dict[int, OperatorMetric]()
    for op_metric in request.operator_metrics:
        operator_metrics[op_metric.operator_id] = OperatorMetric(
            operator_id=op_metric.operator_id,
            output_rows=op_metric.output_rows,
        )
    return operator_metrics


@dataclass
class StageOperator:
    job_id: str = ""
    job_name: str = ""
    stage_id: int = 0
    current_op_id: int = 0
    parent_op_id: int = 0

    operator_type: str = ""

    # Predicted values
    predict_output_rows: int = 0
    is_real: bool = False

    # Statistics
    stat_num_rows_exact: float = 0.0
    stat_num_rows: float = 0.0
    stat_total_byte_size_exact: float = 0.0
    stat_total_byte_size: float = 0.0
    column_stats: str = ""

    topk_fetch: Optional[int] = None
    sort_expr: str = ""
    preserve_partitioning: bool = False

    agg_mode: str = ""
    agg_gby: str = ""
    agg_aggr: str = ""
    agg_limit: Optional[int] = None
    agg_input_order_mode: str = ""

    coalesce_batch_target_batch_size: int = 0
    coalesce_batch_fetch: Optional[int] = None

    filter_predicate: str = ""
    filter_projection: str = ""

    hj_mode: str = ""
    hj_join_type: str = ""
    hj_on: str = ""
    hj_filter: str = ""
    hj_projections: str = ""

    nlj_join_type: str = ""
    nlj_filter: str = ""
    nlj_projections: str = ""

    smj_join_type: str = ""
    smj_on: str = ""
    smj_filter: str = ""

    sort_required_expr: str = ""

    shj_mode: str = ""
    shj_join_type: str = ""
    shj_on: str = ""
    shj_filter: str = ""

    global_limit_skip: int = 0
    global_limit_fetch: Optional[int] = None

    local_limit_fetch: int = 0

    memory_partitions: int = 0
    memory_partition_sizes: str = ""
    memory_output_ordering: str = ""
    memory_constraints: str = ""

    lazy_memory_partitions: int = 0
    lazy_memory_batch_generators: str = ""

    projection_expr: str = ""

    recursive_query_name: str = ""
    recursive_query_is_distinct: bool = False

    repartition_name: str = ""
    repartition_partitioning: str = ""
    repartition_input_partitions: int = 0
    repartition_preserve_order: bool = False
    repartition_sort_exprs: Optional[str] = None

    partial_sort_tok_fetch: Optional[int] = None
    partial_sort_expr: str = ""
    partial_sort_common_prefix_length: int = 0

    sort_preserving_merge_fetch: Optional[int] = None

    work_table_name: str = ""

    streaming_table_partition_sizes: int = 0
    streaming_table_projection_schema: str = ""
    streaming_table_infinite_source: bool = False
    streaming_table_fetch: Optional[int] = None
    streaming_table_ordering: str = ""

    statistics_col_count: int = 0
    statistics_row_count: str = ""

    bounded_window_wdw: str = ""
    bounded_window_input_order_mode: str = ""

    window_agg_wdw: str = ""

    memory_table_partitions: int = 0

    parquet_base_config: str = ""
    parquet_predicate: str = ""
    parquet_prunning_predicate: str = ""

    csv_base_config: str = ""

    parquet_sink_file_group: str = ""

    shuffle_reader_partitions: int = 0

    shuffle_writer_output_partitioning: str = ""

    unresolved_shuffle_output_partitioning: str = ""

    shuffle_read_stage_id: Optional[int] = None

    def update_metrics(self, operator_metric: OperatorMetric):
        """
        Update predicted output rows and bytes for the current operator
        """
        self.predict_output_rows = operator_metric.output_rows

    def reset_metrics(self):
        self.predict_output_rows = 0
        self.is_real = False

    def __repr__(self) -> str:
        return (
            f"StageOperator(job_id={self.job_id}, job_name={self.job_name}, stage_id={self.stage_id}, "
            f"current_op_id={self.current_op_id}, parent_op_id={self.parent_op_id}, operator_type={self.operator_type}, "
            f"predict_output_rows={self.predict_output_rows}, "
            f"is_real={self.is_real}, "
            f"shuffle_read_stage_id={self.shuffle_read_stage_id})"
        )


class StageOperators:
    def __init__(self, stage_operators: dict[int, StageOperator], root_op_id: Optional[int] = None):
        self.op_dict = stage_operators
        self.op_deps = dict[int, list[int]]()
        self.topological_order: list[int] = []
        self.root_op_id: Optional[int] = None
        # current stage.op_id => dep stage id
        self.op_input_stages = dict[int, int]()
        self._build_op_deps(stage_operators, root_op_id=root_op_id)

    def op_count(self) -> int:
        """
        Return the number of operators.
        """
        return len(self.op_dict)

    def update_op_metrics(self, op_id: int, operator_metric: OperatorMetric):
        """
        Update predicted output rows and bytes for the specified operator.
        """
        if op_id not in self.op_dict:
            raise ValueError(f"Operator ID {op_id} not found in stage operators.")
        self.op_dict[op_id].update_metrics(operator_metric)

    def reset_op_metrics(self, op_id: int):
        self.op_dict[op_id].reset_metrics()

    def get_stage_metrics(self) -> OperatorMetric:
        if not self.root_op_id:
            raise ValueError("Root operator not found.")
        shuffle_writer_op = self.op_dict[self.root_op_id]
        if shuffle_writer_op is None or shuffle_writer_op.operator_type != "ShuffleWriterExec":
            raise ValueError(f"Root operator is not a ShuffleWriterExec, but {shuffle_writer_op.operator_type}")
        return OperatorMetric(
            operator_id=shuffle_writer_op.current_op_id,
            output_rows=shuffle_writer_op.predict_output_rows,
        )

    def update_op_card_predict(self, op_card_feature_builder, op_card_model) -> bool:
        reach_update_threshold = False
        for op_id in self.topological_order:
            op = self.op_dict[op_id]
            origin_output_rows = op.predict_output_rows
            if op.is_real:
                continue
            op.reset_metrics()
            op_card_feature = op_card_feature_builder.build_feature(op, self.get_sub_tree(op_id)).encode()
            predict_output_rows = op_card_model.predict(op_card_feature)
            diff = abs(predict_output_rows - origin_output_rows)
            if diff > 10000 and diff / max(origin_output_rows, 1) > 10:
                reach_update_threshold = True
            op.update_metrics(OperatorMetric(op_id, int(predict_output_rows)))
        return reach_update_threshold

    def get_operator(self, op_id: int) -> Optional[StageOperator]:
        """
        Get the operator object for the specified operator ID.
        """
        return self.op_dict.get(op_id, None)

    def get_children_operators(self, op_id: int) -> list[StageOperator]:
        """
        Get all child operators for the specified operator ID.
        """
        if op_id not in self.op_deps:
            return []
        return [self.op_dict[child_op_id] for child_op_id in self.op_deps[op_id]]

    def _build_op_deps(self, stage_operators: dict[int, StageOperator], root_op_id: Optional[int] = None):
        """
        Builds a dictionary of stage dependencies from the stage operators.
        Also builds topological order and input stages during construction.
        """
        root_id = root_op_id
        in_degree = dict[int, int]()

        # Build dependency graph and in-degree count
        for op_id, op in stage_operators.items():
            in_degree[op_id] = 0
            if op.parent_op_id == 0:
                root_id = op_id
                continue
            self.op_deps.setdefault(op.parent_op_id, []).append(op_id)
        # logger.debug(f"Operator dependencies: {self.op_deps}")

        # Calculate in-degree and identify input stages
        for parent_id, children in self.op_deps.items():
            for child_id in children:
                in_degree[child_id] = in_degree.get(child_id, 0) + 1

        # Identify input stages for leaf nodes (UnresolvedShuffle/ShuffleReader)
        for op_id in self.op_dict:
            if op_id not in self.op_deps or len(self.op_deps[op_id]) == 0:  # Leaf node
                op = self.op_dict[op_id]
                if op.shuffle_read_stage_id:
                    self.op_input_stages[op_id] = int(op.shuffle_read_stage_id)

        # Build topological sort
        queue = [op_id for op_id in in_degree if in_degree[op_id] == 0]

        while queue:
            current = queue.pop(0)
            self.topological_order.append(current)

            # Update in-degree of child nodes
            for child_id in self.op_deps.get(current, []):
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)

        if root_id is None:
            raise ValueError("No root operator found in the stage operators.")
        self.root_op_id = root_id

    def get_sub_tree(self, op_id: int) -> "StageOperators":
        """
        Get the subtree plan with the specified op_id as the root.
        """
        if op_id not in self.op_dict:
            raise ValueError(f"Operator ID {op_id} not found in stage operators.")
        sub_tree: dict[int, StageOperator] = {op_id: self.op_dict[op_id]}
        children_op_ids = self.op_deps.get(op_id, [])
        for child_op_id in children_op_ids:
            sub_tree.update(self.get_sub_tree(child_op_id).op_dict)
        return StageOperators(sub_tree, root_op_id=op_id)

    def get_all_sub_trees(self) -> dict[int, "StageOperators"]:
        """
        Get all possible subtree plans.
        For each node, return the subtree with that node as the root.
        """
        sub_trees = dict[int, StageOperators]()

        def collect_subtrees(op_id: int):
            # Subtree with current node as root
            sub_tree = self.get_sub_tree(op_id)
            sub_trees[op_id] = sub_tree
            # Recursively collect subtrees for all child nodes
            for child_op_id in self.op_deps.get(op_id, []):
                collect_subtrees(child_op_id)

        for op_id in self.op_dict:
            collect_subtrees(op_id)

        return sub_trees

    def get_tree_str(self, op_id: Optional[int] = None, prefix: str = "", is_last: bool = True) -> str:
        """
        Get the tree structure string of operators
        """
        if op_id is None:
            op_id = self.root_op_id

        if op_id not in self.op_dict:
            return ""

        operator = self.op_dict[op_id]

        # Build current node
        connector = "└── " if is_last else "├── "
        result = f"{prefix}{connector}{operator.operator_type} (id: {op_id})\n"

        # Get child nodes and recursively build
        children = self.op_deps.get(op_id, [])
        for i, child_id in enumerate(children):
            is_last_child = i == len(children) - 1
            next_prefix = prefix + ("    " if is_last else "│   ")
            result += self.get_tree_str(child_id, next_prefix, is_last_child)

        return result

    def __repr__(self):
        return f"StageOperators(root_op_id={self.root_op_id}, op_count={self.op_count()})\n" + self.get_tree_str()


def parse_precision(precision_str: str) -> tuple[float, float]:
    """Parse precision string"""
    precision_type = precision_str.split("(")[0].strip()
    match precision_type:
        case "Absent":
            return 0.0, 0.0
        case "Exact":
            value = float(precision_str.split("(")[1].split(")")[0])
            return 1.0, value
        case "Inexact":
            value = float(precision_str.split("(")[1].split(")")[0])
            return 0.5, value
        case _:
            raise ValueError(f"Unknown precision type: {precision_type}")


def parse_stage_operators(stage) -> StageOperators:
    operators = dict[int, StageOperator]()

    for operator in stage.operators:
        stat_num_rows_exact, stat_num_rows = parse_precision(operator.stat_num_rows)
        stat_total_byte_size_exact, stat_total_byte_size = parse_precision(operator.stat_total_byte_size)
        op = StageOperator(
            job_id=operator.job_id,
            job_name=operator.job_name,
            stage_id=operator.stage_id,
            current_op_id=operator.current_op_id,
            parent_op_id=operator.parent_op_id,
            operator_type=operator.operator_type,
            # Statistics
            stat_num_rows_exact=stat_num_rows_exact,
            stat_num_rows=stat_num_rows,
            stat_total_byte_size_exact=stat_total_byte_size_exact,
            stat_total_byte_size=stat_total_byte_size,
            column_stats=operator.column_stats,
            topk_fetch=operator.topk_fetch if operator.HasField("topk_fetch") else None,
            sort_expr=operator.sort_expr,
            preserve_partitioning=operator.preserve_partitioning,
            agg_mode=operator.agg_mode,
            agg_gby=operator.agg_gby,
            agg_aggr=operator.agg_aggr,
            agg_limit=operator.agg_limit if operator.HasField("agg_limit") else None,
            agg_input_order_mode=operator.agg_input_order_mode,
            coalesce_batch_target_batch_size=operator.coalesce_batch_target_batch_size,
            coalesce_batch_fetch=operator.coalesce_batch_fetch if operator.HasField("coalesce_batch_fetch") else None,
            filter_predicate=operator.filter_predicate,
            filter_projection=operator.filter_projection,
            hj_mode=operator.hj_mode,
            hj_join_type=operator.hj_join_type,
            hj_on=operator.hj_on,
            hj_filter=operator.hj_filter,
            hj_projections=operator.hj_projections,
            nlj_join_type=operator.nlj_join_type,
            nlj_filter=operator.nlj_filter,
            nlj_projections=operator.nlj_projections,
            smj_join_type=operator.smj_join_type,
            smj_on=operator.smj_on,
            smj_filter=operator.smj_filter,
            sort_required_expr=operator.sort_required_expr,
            shj_mode=operator.shj_mode,
            shj_join_type=operator.shj_join_type,
            shj_on=operator.shj_on,
            shj_filter=operator.shj_filter,
            global_limit_skip=operator.global_limit_skip,
            global_limit_fetch=operator.global_limit_fetch if operator.HasField("global_limit_fetch") else None,
            local_limit_fetch=operator.local_limit_fetch,
            memory_partitions=operator.memory_partitions,
            memory_partition_sizes=operator.memory_partition_sizes,
            memory_output_ordering=operator.memory_output_ordering,
            memory_constraints=operator.memory_constraints,
            lazy_memory_partitions=operator.lazy_memory_partitions,
            lazy_memory_batch_generators=operator.lazy_memory_batch_generators,
            projection_expr=operator.projection_expr,
            recursive_query_name=operator.recursive_query_name,
            recursive_query_is_distinct=operator.recursive_query_is_distinct,
            repartition_name=operator.repartition_name,
            repartition_partitioning=operator.repartition_partitioning,
            repartition_input_partitions=operator.repartition_input_partitions,
            repartition_preserve_order=operator.repartition_preserve_order,
            repartition_sort_exprs=operator.repartition_sort_exprs
            if operator.HasField("repartition_sort_exprs")
            else None,
            partial_sort_tok_fetch=operator.partial_sort_tok_fetch
            if operator.HasField("partial_sort_tok_fetch")
            else None,
            partial_sort_expr=operator.partial_sort_expr,
            partial_sort_common_prefix_length=operator.partial_sort_common_prefix_length,
            sort_preserving_merge_fetch=operator.sort_preserving_merge_fetch
            if operator.HasField("sort_preserving_merge_fetch")
            else None,
            work_table_name=operator.work_table_name,
            streaming_table_partition_sizes=operator.streaming_table_partition_sizes,
            streaming_table_projection_schema=operator.streaming_table_projection_schema,
            streaming_table_infinite_source=operator.streaming_table_infinite_source,
            streaming_table_fetch=operator.streaming_table_fetch
            if operator.HasField("streaming_table_fetch")
            else None,
            streaming_table_ordering=operator.streaming_table_ordering,
            statistics_col_count=operator.statistics_col_count,
            statistics_row_count=operator.statistics_row_count,
            bounded_window_wdw=operator.bounded_window_wdw,
            bounded_window_input_order_mode=operator.bounded_window_input_order_mode,
            window_agg_wdw=operator.window_agg_wdw,
            memory_table_partitions=operator.memory_table_partitions,
            parquet_base_config=operator.parquet_base_config,
            parquet_predicate=operator.parquet_predicate,
            parquet_prunning_predicate=operator.parquet_prunning_predicate,
            csv_base_config=operator.csv_base_config,
            parquet_sink_file_group=operator.parquet_sink_file_group,
            shuffle_reader_partitions=operator.shuffle_reader_partitions,
            shuffle_writer_output_partitioning=operator.shuffle_writer_output_partitioning,
            unresolved_shuffle_output_partitioning=operator.unresolved_shuffle_output_partitioning,
            shuffle_read_stage_id=operator.shuffle_read_stage_id
            if operator.HasField("shuffle_read_stage_id")
            else None,
        )
        operators[op.current_op_id] = op
    return StageOperators(operators)
