use ballista::{extension::SessionContextExt, prelude::SessionConfigExt};
use ballista_core::object_store::{
    custom_runtime_env_with_s3_key_options, custom_session_state_with_s3_support,
};
use datafusion::{
    common::HashMap,
    datasource::listing::ListingTableUrl,
    error::Result,
    execution::submit_context::{
        BenchmarkContext, BenchmarkType, CustomResourceConfig, CustomResourceConfigs,
        QueryContext, ResourceContext, SubmitContext, SubmitMode,
    },
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::{TryStreamExt, future};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    time::Instant,
};
use tokio::time::Duration;

use tracing::{debug, info};

use crate::query::Query;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageCustomResourceConfig {
    pub stage_id: u64,
    pub vm_type_name: String,
    pub stage_vm_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryCustomResourceConfig {
    pub id: u64,
    pub stages: Vec<StageCustomResourceConfig>,
}

fn parse_custom_resource_configs(
    file_path: &PathBuf,
) -> HashMap<u64, CustomResourceConfigs> {
    let file = match File::open(file_path) {
        Ok(f) => f,
        Err(_) => {
            tracing::error!(
                "Failed to open custom resource config file: {:?}",
                file_path
            );
            return HashMap::new();
        }
    };
    let reader = BufReader::new(file);
    let mut configs = HashMap::new();

    for (line_num, line) in reader.lines().enumerate() {
        let line = match line {
            Ok(l) => l,
            Err(_) => {
                tracing::error!(
                    "Failed to read line {} from custom resource config file",
                    line_num
                );
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }

        let query_config: QueryCustomResourceConfig = match serde_json::from_str(&line) {
            Ok(cfg) => cfg,
            Err(_) => {
                tracing::error!("Failed to parse JSON on line {}: {}", line_num, line);
                continue;
            }
        };
        let mut query_custom_config = vec![];

        for stage in query_config.stages {
            let custom_config = CustomResourceConfig {
                stage_id: stage.stage_id,
                vm_type_name: stage.vm_type_name,
                stage_vm_count: stage.stage_vm_count,
            };
            query_custom_config.push(custom_config);
        }
        configs.insert(
            query_config.id,
            CustomResourceConfigs {
                configs: query_custom_config,
            },
        );
    }
    configs
}

#[derive(Clone)]
pub struct RunOptions {
    pub scheduler_host: String,
    pub scheduler_port: u16,
    pub submit_mode: String,
    pub benchmark_type: String,
    pub benchmark_name: String,
    pub sf: u64,
    pub partition_count: u64,
    pub vm_type_name: Option<String>,
    pub stage_vm_count: Option<u64>,
    pub custom_resource_configs: HashMap<u64, CustomResourceConfigs>,
    pub data_source: String,
    pub query: Query,
}

impl RunOptions {
    pub fn new(
        scheduler_host: String,
        scheduler_port: u16,
        benchmark_type: String,
        benchmark_name: String,
        sf: u64,
        partition_count: u64,
        vm_type_name: Option<String>,
        stage_vm_count: Option<u64>,
        custom_resource_config_file: Option<PathBuf>,
        data_source: String,
        query: Query,
        submit_mode: String,
    ) -> Self {
        let mut custom_resource_configs = HashMap::new();
        if let Some(custom_resource_config_file) = custom_resource_config_file {
            tracing::info!(
                "Using custom resource config file: {:?}",
                custom_resource_config_file
            );
            custom_resource_configs =
                parse_custom_resource_configs(&custom_resource_config_file);
        }
        Self {
            scheduler_host,
            scheduler_port,
            submit_mode,
            benchmark_type,
            benchmark_name,
            sf,
            partition_count,
            vm_type_name,
            stage_vm_count,
            custom_resource_configs,
            data_source,
            query,
        }
    }
}

fn to_submit_context(
    options: &RunOptions,
    submit_timestamp: String,
) -> Result<SubmitContext> {
    let benchmark_type = match options.benchmark_type.as_str() {
        "TPCH" => BenchmarkType::TPCH,
        "TPCDS" => BenchmarkType::TPCDS,
        "CLICKBENCH" => BenchmarkType::CK,
        other => {
            return Err(datafusion::error::DataFusionError::Execution(format!(
                "Unsupported benchmark type: {}",
                other
            )));
        }
    };

    let submit_mode = match options.submit_mode.as_str() {
        "prepare" => SubmitMode::Prepare,
        "collect" => SubmitMode::Collect,
        "execute" => SubmitMode::Execute,
        other => {
            return Err(datafusion::error::DataFusionError::Execution(format!(
                "Unsupported submit mode: {}",
                other
            )));
        }
    };

    let query_custom_resource_configs = options
        .custom_resource_configs
        .get(&(options.query.id as u64))
        .cloned();

    Ok(SubmitContext {
        submit_mode,
        query_context: Some(QueryContext {
            id: options.query.id as u64,
            query_id: options.query.query_id as u64,
            query_name: options.query.query_name(),
            sql: options.query.sql.clone(),
        }),
        benchmark_context: Some(BenchmarkContext {
            benchmark_type,
            benchmark_name: options.benchmark_name.clone(),
            sf: options.sf,
            partition_count: options.partition_count,
        }),
        resource_context: match (&options.vm_type_name, options.stage_vm_count) {
            (Some(vm_type_name), Some(stage_vm_count)) => Some(ResourceContext {
                vm_type_name: vm_type_name.clone(),
                stage_vm_count,
            }),
            _ => None,
        },
        custom_resource_configs: query_custom_resource_configs,
        submit_timestamp,
        constraints_context: None,
    })
}

pub async fn run_sql(options: &RunOptions, submit_timestamp: String) -> Result<()> {
    let sql = options.query.sql.clone();
    debug!("Running SQL: {}", sql);

    // let mut config = SessionConfig::new_with_ballista()
    //     .with_target_partitions(options.partition_count as usize);
    // config.options_mut().execution.parquet.binary_as_string = true;

    let scheduler_address =
        format!("df://{}:{}", options.scheduler_host, options.scheduler_port);
    let submit_context = to_submit_context(&options, submit_timestamp)?;

    let state = custom_session_state_with_s3_support(
        custom_runtime_env_with_s3_key_options()
            .with_target_partitions(options.partition_count as usize),
    )?
    .with_submit_context(submit_context);

    let ctx = SessionContext::remote_with_state(&scheduler_address, state).await?;
    let table_path = ListingTableUrl::parse(&options.data_source)?;
    let state = ctx.state();
    let store = state.runtime_env().object_store(&table_path)?;

    debug!("Listing files in S3 bucket: {}", table_path);
    let files = table_path
        .list_all_files(&state, store.as_ref(), ".parquet")
        .await?
        .try_filter(|f| future::ready(f.size > 0))
        .try_collect::<Vec<_>>()
        .await?;

    for file in files {
        debug!("Registering file: {}, size: {}", file.location, file.size);
        let _ = ctx
            .register_parquet(
                file.location.filename().unwrap().split('.').next().unwrap(),
                format!(
                    "{}{}",
                    options.data_source,
                    file.location.filename().unwrap()
                ),
                ParquetReadOptions::new(),
            )
            .await;
    }

    let start = Instant::now();
    let query_future = async {
        let df = ctx.sql(&sql).await?;
        df.collect().await
    };
    let batches = match tokio::time::timeout(Duration::from_secs(300), query_future).await
    {
        Ok(result) => result?, // Query's own error
        Err(_) => {
            return Err(datafusion::error::DataFusionError::Execution(
                "Query timed out after 300 seconds".to_string(),
            ));
        }
    };
    let elapsed = start.elapsed();
    info!(
        "Query[{}] completed in {:.2} ms, {} batches",
        options.query.query_name(),
        elapsed.as_secs_f64() * 1000.0,
        batches.len()
    );
    Ok(())
}
