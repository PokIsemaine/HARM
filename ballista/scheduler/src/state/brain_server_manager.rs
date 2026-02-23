// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use std::collections::HashMap;
use std::env;
use std::sync::Arc;
use std::time::Duration;

use ballista_core::error::{BallistaError, Result};
use ballista_core::serde::brain_server_pb::{
    OperatorMetric, ScheduleResult, ScheduleStage, StageOperator, SubmitJobInfo,
    SubmitStageInfo, UpdateStageResolved, UpdateStageSuccessful,
};
use ballista_core::serde::submit_context_pb::{
    BenchmarkContextPb, BenchmarkTypePb, ConstraintsContextPb, QueryContextPb,
    ResourceContextPb, SubmitContextPb, SubmitModePb,
};
use dashmap::DashMap;
use datafusion::execution::submit_context::{BenchmarkType, SubmitContext, SubmitMode};
use datafusion::execution::SessionState;
use datafusion::physical_plan::{CsvMetricsRow, ExplainCsvRow};
use log::{debug, error, info, warn};
use tonic::transport::{Channel, Endpoint};

use ballista_core::serde::brain_server_pb::brain_server_client::BrainServerClient;

/// Client manager for brain server
type BrainServerClients = Arc<DashMap<String, BrainServerClient<Channel>>>;

/// BrainServer manager handles the communication with Python brain server
/// which provides advanced scheduling policies and resource management capabilities
#[derive(Clone)]
pub struct BrainServerManager {
    /// Client connection to the brain server
    clients: BrainServerClients,
    /// Brain server address
    brain_server_addr: String,
}

impl BrainServerManager {
    /// Create a new BrainServerManager instance
    pub fn new(brain_server_addr: String) -> Self {
        Self {
            clients: Default::default(),
            brain_server_addr,
        }
    }

    async fn create_client(addr: &str) -> Result<BrainServerClient<Channel>> {
        let url = format!("http://{}", addr);
        let channel = Endpoint::from_shared(url)
            .map_err(|e| BallistaError::General(format!("Invalid endpoint: {}", e)))?
            .timeout(Duration::from_secs(30))
            .connect_timeout(Duration::from_secs(10))
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .connect()
            .await
            .map_err(|e| BallistaError::General(format!("Failed to connect: {}", e)))?;
        Ok(BrainServerClient::new(channel))
    }

    async fn retry_call<F, T>(
        &self,
        operation_name: &str,
        mut op: F,
        max_retries: u32,
    ) -> Result<T>
    where
        F: FnMut() -> futures::future::BoxFuture<'static, Result<T>>,
    {
        let mut retries = 0;
        loop {
            match op().await {
                Ok(result) => {
                    if retries > 0 {
                        info!(
                            "Operation {} succeeded after {} retries",
                            operation_name, retries
                        );
                    }
                    return Ok(result);
                }
                Err(e) if retries < max_retries => {
                    retries += 1;
                    let wait_ms = 200 * retries as u64;
                    warn!(
                        "Operation {} failed (attempt {}/{}): {}. Retrying in {}ms...",
                        operation_name, retries, max_retries, e, wait_ms
                    );
                    self.clients.remove("default_client_id");
                    tokio::time::sleep(Duration::from_millis(wait_ms)).await;
                }
                Err(e) => {
                    error!(
                        "Operation {} failed after {} retries: {}",
                        operation_name, max_retries, e
                    );
                    return Err(e);
                }
            }
        }
    }

    // When submitting a job, send job information to brain server
    pub async fn submit_job(
        &self,
        job_id: &str,
        job_name: &str,
        session_state: &SessionState,
        graph_stages: &Vec<Vec<ExplainCsvRow>>,
        stage_partitions_dict: &HashMap<usize, usize>,
    ) -> Result<()> {
        if !check_brain_server_on() {
            return Ok(());
        }
        // Here we would send a scheduling job request to the brain server
        // This is a placeholder for the actual implementation
        info!("Submitting job to brain server");

        let schedule_stages = graph_stages
            .iter()
            .map(|stage| {
                let stage_operators = stage
                    .iter()
                    .map(|op| explain_csv_row_to_stage_operator(op))
                    .collect::<Vec<_>>();
                let stage_id = stage.first().unwrap().stage_id.clone();
                let stage_output_links = stage.first().unwrap().output_links.clone();
                SubmitStageInfo {
                    stage_id: stage_id as u64,
                    output_links: stage_output_links
                        .into_iter()
                        .map(|x| x as u64)
                        .collect(),
                    operators: stage_operators,
                    stage_partitions: stage_partitions_dict
                        .get(&(stage_id as usize))
                        .map(|&v| v as u64)
                        .unwrap_or(1),
                }
            })
            .collect::<Vec<_>>();

        let submit_context_pb = session_state.submit_context().unwrap().clone().into();
        let submit_info = SubmitJobInfo {
            job_id: job_id.to_string(),
            job_name: job_name.to_string(),
            submit_context: Some(submit_context_pb),
            stages: schedule_stages,
        };

        let brain_server_addr = self.brain_server_addr.clone();
        self.retry_call(
            "submit_job",
            || {
                let info = submit_info.clone();
                let addr = brain_server_addr.clone();
                Box::pin(async move {
                    let mut client = Self::create_client(&addr).await?;
                    let response = client.submit_job(info).await.map_err(|e| {
                        BallistaError::General(format!("Failed to submit job: {}", e))
                    })?;
                    debug!(
                        "Received submit_job response from brain server: {:?}",
                        response
                    );
                    Ok(())
                })
            },
            3,
        )
        .await
    }

    pub async fn update_stage_to_success(
        &self,
        job_id: &str,
        stage_id: u64,
        operator_metrics: HashMap<usize, CsvMetricsRow>,
    ) -> Result<()> {
        if !check_brain_server_on() {
            return Ok(());
        }

        // Here we would send a job stage update request to the brain server
        // This is a placeholder for the actual implementation
        info!("Sending job stage update request to brain server");
        let operator_metrics: Vec<OperatorMetric> = operator_metrics
            .into_iter()
            .map(|(op_id, row)| OperatorMetric {
                operator_id: op_id as u64,
                output_rows: row.output_rows.unwrap_or(0) as u64,
                output_bytes: 0,
            })
            .collect();

        let update_info = UpdateStageSuccessful {
            job_id: job_id.to_string(),
            stage_id: stage_id,
            operator_metrics: operator_metrics,
        };

        let brain_server_addr = self.brain_server_addr.clone();
        self.retry_call(
            "update_stage_to_success",
            || {
                let info = update_info.clone();
                let addr = brain_server_addr.clone();
                Box::pin(async move {
                    let mut client = Self::create_client(&addr).await?;
                    let response =
                        client.update_stage_to_success(info).await.map_err(|e| {
                            BallistaError::General(format!(
                                "Failed to update stage to success: {}",
                                e
                            ))
                        })?;
                    debug!("Received update_stage_to_success response: {:?}", response);
                    Ok(())
                })
            },
            3,
        )
        .await
    }

    pub async fn update_stage_to_resolved(
        &self,
        job_id: &str,
        stage_id: u64,
        resolved_stage_operators: &Vec<ExplainCsvRow>,
    ) -> Result<()> {
        if !check_brain_server_on() {
            return Ok(());
        }

        info!(
            "Sending stage {} resolved update to brain server for job {}",
            stage_id, job_id
        );

        let operators = resolved_stage_operators
            .iter()
            .map(|row| explain_csv_row_to_stage_operator(row))
            .collect();

        let update_info = UpdateStageResolved {
            job_id: job_id.to_string(),
            stage_id,
            operators,
        };

        let brain_server_addr = self.brain_server_addr.clone();
        self.retry_call(
            "update_stage_to_resolved",
            || {
                let info = update_info.clone();
                let addr = brain_server_addr.clone();
                Box::pin(async move {
                    let mut client = Self::create_client(&addr).await?;
                    let response =
                        client.update_stage_to_resolved(info).await.map_err(|e| {
                            BallistaError::General(format!(
                                "Failed to update stage to resolved: {}",
                                e
                            ))
                        })?;
                    debug!("Received update_stage_to_resolved response: {:?}", response);
                    Ok(())
                })
            },
            3,
        )
        .await
    }

    pub async fn recommend_stage_schedule(
        &self,
        job_id: &str,
        stage_id: u64,
    ) -> Result<ScheduleResult> {
        if !check_brain_server_on() {
            return Ok(ScheduleResult {
                status: "brain_server_off".to_owned(),
                schedule_policy: vec![],
            });
        }

        info!(
            "Requesting stage {} schedule recommendation from brain server for job {}",
            stage_id, job_id
        );

        let schedule_stage = ScheduleStage {
            job_id: job_id.to_string(),
            stage_id,
        };

        let brain_server_addr = self.brain_server_addr.clone();
        self.retry_call(
            "recommend_stage_schedule",
            || {
                let stage = schedule_stage.clone();
                let addr = brain_server_addr.clone();
                Box::pin(async move {
                    let mut client = Self::create_client(&addr).await?;
                    let response =
                        client.recommend_stage_schedule(stage).await.map_err(|e| {
                            BallistaError::General(format!(
                                "Failed to recommend stage schedule: {}",
                                e
                            ))
                        })?;
                    let result = response.into_inner();
                    info!(
                        "Received schedule recommendation from brain server: status={}",
                        result.status
                    );
                    Ok(result)
                })
            },
            3,
        )
        .await
    }

    pub async fn register_executor(
        &self,
        executor_id: String,
        vm_spec_id: String,
        ecs_instance_id: String,
    ) -> Result<()> {
        if !check_brain_server_on() {
            return Ok(());
        }

        info!("Registering executor {} to brain server", executor_id);

        let register_request =
            ballista_core::serde::brain_server_pb::BsRegisterExecutor {
                executor_id: executor_id.clone(),
                vm_spec_id: vm_spec_id.clone(),
                ecs_instance_id: ecs_instance_id.clone(),
            };

        let brain_server_addr = self.brain_server_addr.clone();
        self.retry_call(
            "register_executor",
            || {
                let request = register_request.clone();
                let addr = brain_server_addr.clone();
                Box::pin(async move {
                    let mut client = Self::create_client(&addr).await?;
                    let response =
                        client.register_executor(request).await.map_err(|e| {
                            BallistaError::General(format!(
                                "Failed to register executor: {}",
                                e
                            ))
                        })?;
                    debug!("Received register_executor response: {:?}", response);
                    // Check response status
                    let status = response.into_inner().status;
                    if status != "success" {
                        return Err(BallistaError::General(format!(
                            "Executor registration failed with status: {}",
                            status
                        )));
                    }
                    Ok(())
                })
            },
            3,
        )
        .await
    }
}

pub fn check_brain_server_on() -> bool {
    match env::var("BRAIN_SERVER_ON") {
        Ok(val) if val == "on" => true,
        _ => {
            debug!("BRAIN_SERVER_ON environment variable is not set to 'on', brain server is disabled");
            false
        }
    }
}

// TODO: TryInto trait for ExplainCsvRow
pub fn explain_csv_row_to_stage_operator(row: &ExplainCsvRow) -> StageOperator {
    StageOperator {
        job_id: row.job_id.clone(),
        job_name: row.job_name.clone(),
        stage_id: row.stage_id.clone() as u64,
        current_op_id: row.current_op_id.clone() as u64,
        parent_op_id: row.parent_op_id.clone() as u64,
        operator_type: row.operator_type.clone(),
        stat_num_rows: row.stat_num_rows.clone(),
        stat_total_byte_size: row.stat_total_byte_size.clone(),
        column_stats: row.column_stats.clone(),
        topk_fetch: row.topk_fetch.map(|v| v as u64),
        sort_expr: row.sort_expr.clone(),
        preserve_partitioning: row.preserve_partitioning,
        agg_mode: row.agg_mode.clone(),
        agg_gby: row.agg_gby.clone(),
        agg_aggr: row.agg_aggr.clone(),
        agg_limit: row.agg_limit.map(|v| v as u64),
        agg_input_order_mode: row.agg_input_order_mode.clone(),
        coalesce_batch_target_batch_size: row.coalesce_batch_target_batch_size as u64,
        coalesce_batch_fetch: row.coalesce_batch_fetch.map(|v| v as u64),
        filter_predicate: row.filter_predicate.clone(),
        filter_projection: row.filter_projection.clone(),
        hj_mode: row.hj_mode.clone(),
        hj_join_type: row.hj_join_type.clone(),
        hj_on: row.hj_on.clone(),
        hj_filter: row.hj_filter.clone(),
        hj_projections: row.hj_projections.clone(),
        nlj_join_type: row.nlj_join_type.clone(),
        nlj_filter: row.nlj_filter.clone(),
        nlj_projections: row.nlj_projections.clone(),
        smj_join_type: row.smj_join_type.clone(),
        smj_on: row.smj_on.clone(),
        smj_filter: row.smj_filter.clone(),
        sort_required_expr: row.sort_required_expr.clone(),
        shj_mode: row.shj_mode.clone(),
        shj_join_type: row.shj_join_type.clone(),
        shj_on: row.shj_on.clone(),
        shj_filter: row.shj_filter.clone(),
        global_limit_skip: row.global_limit_skip as u64,
        global_limit_fetch: row.global_limit_fetch.map(|v| v as u64),
        local_limit_fetch: row.local_limit_fetch as u64,
        memory_partitions: row.memory_partitions.clone() as u64,
        memory_partition_sizes: row.memory_partition_sizes.clone(),
        memory_output_ordering: row.memory_output_ordering.clone(),
        memory_constraints: row.memory_constraints.clone(),
        lazy_memory_partitions: row.lazy_memory_partitions.clone() as u64,
        lazy_memory_batch_generators: row.lazy_memory_batch_generators.clone(),
        projection_expr: row.projection_expr.clone(),
        recursive_query_name: row.recursive_query_name.clone(),
        recursive_query_is_distinct: row.recursive_query_is_distinct,
        repartition_name: row.repartition_name.clone(),
        repartition_partitioning: row.repartition_partitioning.clone(),
        repartition_input_partitions: row.repartition_input_partitions.clone() as u64,
        repartition_preserve_order: row.repartition_preserve_order,
        repartition_sort_exprs: row.repartition_sort_exprs.clone(),
        partial_sort_tok_fetch: row.partial_sort_tok_fetch.map(|v| v as u64),
        partial_sort_expr: row.partial_sort_expr.clone(),
        partial_sort_common_prefix_length: row.partial_sort_common_prefix_length as u64,
        sort_preserving_merge_fetch: row.sort_preserving_merge_fetch.map(|v| v as u64),
        work_table_name: row.work_table_name.clone(),
        streaming_table_partition_sizes: row.streaming_table_partition_sizes.clone()
            as u64,
        streaming_table_projection_schema: row.streaming_table_projection_schema.clone(),
        streaming_table_infinite_source: row.streaming_table_infinite_source,
        streaming_table_fetch: row.streaming_table_fetch.map(|v| v as u64),
        streaming_table_ordering: row.streaming_table_ordering.clone(),
        statistics_col_count: row.statistics_col_count as u64,
        statistics_row_count: row.statistics_row_count.clone(),
        bounded_window_wdw: row.bounded_window_wdw.clone(),
        bounded_window_input_order_mode: row.bounded_window_input_order_mode.clone(),
        window_agg_wdw: row.window_agg_wdw.clone(),
        memory_table_partitions: row.memory_table_partitions.clone() as u64,
        parquet_base_config: row.parquet_base_config.clone(),
        parquet_predicate: row.parquet_predicate.clone(),
        parquet_prunning_predicate: row.parquet_prunning_predicate.clone(),
        csv_base_config: row.csv_base_config.clone(),
        parquet_sink_file_group: row.parquet_sink_file_group.clone(),
        shuffle_reader_partitions: row.shuffle_reader_partitions.clone() as u64,
        shuffle_writer_output_partitioning: row
            .shuffle_writer_output_partitioning
            .clone(),
        unresolved_shuffle_output_partitioning: row
            .unresolved_shuffle_output_partitioning
            .clone(),
        shuffle_read_stage_id: row.shuffle_read_stage_id.map(|v| v as u64),
    }
}

pub fn submit_context_to_pb(session_submit_context: &SubmitContext) -> SubmitContextPb {
    let benchmark_context = &session_submit_context.benchmark_context;
    let query_context = &session_submit_context.query_context;
    let resource_context = &session_submit_context.resource_context;
    let custom_resource_configs = &session_submit_context.custom_resource_configs;
    let constraints_context = &session_submit_context.constraints_context;
    SubmitContextPb {
        submit_mode: match session_submit_context.submit_mode {
            SubmitMode::Prepare => SubmitModePb::PrepareMode.into(),
            SubmitMode::Collect => SubmitModePb::CollectMode.into(),
            SubmitMode::Execute => SubmitModePb::ExecuteMode.into(),
        },
        benchmark_context: match benchmark_context {
            Some(ctx) => Some(BenchmarkContextPb {
                benchmark_type: match ctx.benchmark_type {
                    BenchmarkType::TPCH => BenchmarkTypePb::Tpcds.into(),
                    BenchmarkType::TPCDS => BenchmarkTypePb::Tpcds.into(),
                    BenchmarkType::CK => BenchmarkTypePb::Ck.into(),
                },
                benchmark_name: ctx.benchmark_name.clone(),
                sf: ctx.sf,
                partition_count: ctx.partition_count,
            }),
            None => None,
        },
        query_context: match query_context {
            Some(ctx) => Some(QueryContextPb {
                id: ctx.id.clone(),
                query_id: ctx.query_id.clone(),
                query_name: ctx.query_name.clone(),
                sql: ctx.sql.clone(),
            }),
            None => None,
        },
        resource_context: match resource_context {
            Some(ctx) => Some(ResourceContextPb {
                vm_type_name: ctx.vm_type_name.clone(),
                stage_vm_count: ctx.stage_vm_count,
            }),
            None => None,
        },
        custom_resource_configs: match custom_resource_configs {
            Some(configs) => Some(configs.clone().into()),
            None => None,
        },
        submit_timestamp: session_submit_context.submit_timestamp.clone(),
        constraints_context: match constraints_context {
            Some(ctx) => Some(ConstraintsContextPb {
                expect_min_runtime: ctx.expect_min_runtime,
                expect_max_runtime: ctx.expect_max_runtime,
                expect_min_cost: ctx.expect_min_cost,
                expect_max_cost: ctx.expect_max_cost,
            }),
            None => None,
        },
    }
}
