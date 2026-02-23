use rand::Rng;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use std::{env, fs};

use ballista::prelude::{SessionConfigExt, SessionContextExt};
use ballista_core::object_store::{
    custom_runtime_env_with_s3_key_options, custom_session_state_with_s3_support,
};
use datafusion::{
    datasource::listing::ListingTableUrl,
    execution::submit_context::{self, BenchmarkContext, BenchmarkType, QueryContext},
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use futures::{future, TryStreamExt};
use structopt::StructOpt;

#[derive(Deserialize, Clone)]
struct QueryWithPartial {
    pub id: usize,
    pub query_id: usize,
    pub random_seed: usize,
    pub sql: String,
}

#[derive(StructOpt, Clone)]
#[structopt(verbatim_doc_comment)]
pub struct RunOpt {
    #[structopt(long = "host")]
    host: Option<String>,
    #[structopt(long = "port")]
    port: Option<u16>,
    /// Path to SQL file to execute
    #[structopt(long = "sql-file", short = "f")]
    sql_file: Option<String>,
    /// SQL query string (alternative to --sql-file)
    #[structopt(long = "sql", short = "s")]
    sql_query: Option<String>,
    /// Path to JSON file containing queries
    #[structopt(long = "queries-file", short = "q")]
    queries_file: Option<PathBuf>,
    /// Query ID to execute from JSON file (when using --queries-file)
    #[structopt(long = "query-id")]
    query_id: Option<usize>,
    /// Query index to execute from JSON file (when using --queries-file)
    #[structopt(long = "query-index")]
    query_index: Option<usize>,
    /// Benchmark type: tpch or tpcds (default: tpch)
    #[structopt(long = "benchmark", default_value = "tpch")]
    benchmark: String,
    /// TPCH scale factor (default: 1)
    #[structopt(long = "scale", default_value = "1")]
    scale: u64,
    /// Target number of partitions (default: 16)
    #[structopt(long = "target-partitions", default_value = "16")]
    target_partitions: usize,
}

impl RunOpt {
    fn read_queries_from_json(
        &self,
        path: &PathBuf,
    ) -> Result<Vec<QueryWithPartial>, Box<dyn std::error::Error>> {
        let content = fs::read_to_string(path)?;
        let data: serde_json::Value = serde_json::from_str(&content)?;
        let raw_queries = data["queries"].as_array().ok_or("queries field missing")?;

        let queries: Result<Vec<QueryWithPartial>, _> = raw_queries
            .iter()
            .filter_map(|item| {
                let parse_result =
                    serde_json::from_value::<QueryWithPartial>(item.clone());
                match parse_result {
                    Ok(raw) => Some(Ok(raw)),
                    Err(e) => {
                        eprintln!("Failed to parse query: {}", e);
                        None
                    }
                }
            })
            .collect();

        queries
    }

    fn get_sql(&self) -> Result<QueryWithPartial, Box<dyn std::error::Error>> {
        // Check for conflicts between multiple SQL sources
        let source_count = [
            self.sql_file.is_some(),
            self.sql_query.is_some(),
            self.queries_file.is_some(),
        ]
        .iter()
        .filter(|&&x| x)
        .count();

        if source_count > 1 {
            return Err(
                "Cannot specify multiple SQL sources (--sql-file, --sql, --queries-file)"
                    .into(),
            );
        }

        match (&self.sql_file, &self.sql_query, &self.queries_file) {
            // Read queries from JSON file
            (None, None, Some(json_file)) => {
                if !json_file.exists() {
                    return Err(format!("JSON file not found: {:?}", json_file).into());
                }

                let queries = self.read_queries_from_json(json_file)?;

                if queries.is_empty() {
                    return Err("No valid queries found in JSON file".into());
                }

                // Select query by query_id or query_index
                let selected_query = match (&self.query_id, &self.query_index) {
                    (Some(qid), None) => queries
                        .iter()
                        .find(|q| q.query_id == *qid)
                        .ok_or_else(|| format!("Query with ID {} not found", qid))?,
                    (None, Some(idx)) => {
                        if *idx >= queries.len() {
                            return Err(format!(
                                "Query index {} out of range (max: {})",
                                idx,
                                queries.len() - 1
                            )
                            .into());
                        }
                        &queries[*idx]
                    }
                    (Some(_), Some(_)) => {
                        return Err(
                            "Cannot specify both --query-id and --query-index".into()
                        );
                    }
                    (None, None) => {
                        // Default to first query
                        &queries[0]
                    }
                };

                println!(
                    "Selected query: ID={}, query_id={}, random_seed={}",
                    selected_query.id,
                    selected_query.query_id,
                    selected_query.random_seed
                );
                Ok(selected_query.clone())
            }
            // Read from SQL file
            (Some(file_path), None, None) => {
                if !Path::new(file_path).exists() {
                    return Err(format!("SQL file not found: {}", file_path).into());
                }
                let sql = fs::read_to_string(file_path)?;
                Ok(QueryWithPartial {
                    id: 0,
                    query_id: 0,
                    random_seed: 0,
                    sql: sql.trim().to_string(),
                })
            }
            // Use SQL string directly
            (None, Some(query), None) => Ok(QueryWithPartial {
                id: 0,
                query_id: 0,
                random_seed: 0,
                sql: query.clone(),
            }),
            _ => Err(
                "No SQL source specified (--sql-file, --sql, or --queries-file)".into(),
            ),
        }
    }

    fn get_s3_url(&self) -> String {
        let benchmark_lower = self.benchmark.to_lowercase();
        format!("s3://oss-xg-zsl/{}{}/", benchmark_lower, self.scale)
    }

    fn get_benchmark_type(&self) -> BenchmarkType {
        match self.benchmark.to_lowercase().as_str() {
            "tpcds" => BenchmarkType::TPCDS,
            _ => BenchmarkType::TPCH,
        }
    }

    fn generate_query_id(&self) -> u64 {
        // Use last 6 digits of current timestamp + random number
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let random_part: u64 = rand::rng().random_range(1000..9999);
        (timestamp % 1000000) * 10000 + random_part
    }

    pub async fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        // configure parquet options
        let benchmark_type = self.get_benchmark_type();

        let mut config = SessionConfig::new_with_ballista()
            .with_ballista_job_name(&format!(
                "{}_Q{}",
                self.benchmark.to_lowercase(),
                self.query_id.unwrap_or(0)
            ))
            .with_target_partitions(self.target_partitions);
        {
            let parquet_options = &mut config.options_mut().execution.parquet;
            parquet_options.binary_as_string = true;
        }

        let query_with_partial = self.get_sql()?;
        println!("Executing SQL: {}", query_with_partial.sql);
        println!(
            "Using {} scale factor: {}",
            self.benchmark.to_uppercase(),
            self.scale
        );

        let query_id = match self.query_id {
            Some(id) => {
                println!("Using provided query ID: {}", id);
                id as u64
            }
            None => {
                let gen_id = self.generate_query_id();
                println!("Generated query ID: {}", gen_id);
                gen_id
            }
        };

        let submit_context = submit_context::SubmitContext {
            submit_mode: submit_context::SubmitMode::Execute,
            benchmark_context: Some(BenchmarkContext {
                benchmark_type,
                benchmark_name: format!(
                    "{}_DEMO_SF{}",
                    self.benchmark.to_uppercase(),
                    self.scale
                ),
                sf: self.scale,
                partition_count: 16,
            }),
            query_context: Some(QueryContext {
                id: query_with_partial.id as u64,
                query_id: query_id,
                query_name: format!(
                    "{}_DEMO_SF{}_Q{}",
                    self.benchmark.to_uppercase(),
                    self.scale,
                    query_id
                ),
                sql: query_with_partial.sql.clone(),
            }),
            resource_context: None,
            custom_resource_configs: None,
            submit_timestamp: chrono::Local::now().format("%Y%m%d_%H%M%S").to_string(),
            constraints_context: None,
        };
        let session_config = custom_runtime_env_with_s3_key_options()
            .with_target_partitions(self.target_partitions)
            .with_ballista_job_name(&format!(
                "{}_Q{}",
                self.benchmark.to_lowercase(),
                self.query_id.unwrap_or(0)
            ));

        let state = custom_session_state_with_s3_support(session_config)?
            .with_submit_context(submit_context);
        let scheduler_address = format!(
            "df://{}:{}",
            self.host.clone().unwrap().as_str(),
            self.port.unwrap()
        );

        let ctx = SessionContext::remote_with_state(&scheduler_address, state).await?;

        let url = self.get_s3_url();
        println!("Using S3 URL: {}", url);
        let table_path = ListingTableUrl::parse(&url)?;

        let state = ctx.state();
        let store = state.runtime_env().object_store(&table_path)?;

        let files: Vec<_> = table_path
            .list_all_files(&state, store.as_ref(), ".parquet")
            .await?
            .try_filter(|object_meta| future::ready(object_meta.size > 0))
            .try_collect()
            .await?;

        for file in &files {
            println!("registing file: {}, size: {}", file.location, file.size);
            let _ = ctx
                .register_parquet(
                    file.location.filename().unwrap().split('.').next().unwrap(),
                    format!("{}{}", url, file.location.filename().unwrap()),
                    ParquetReadOptions::new(),
                )
                .await;
        }

        let start = Instant::now();
        let result = ctx.sql(&query_with_partial.sql).await?.collect().await?;
        let elapsed = start.elapsed();
        let ms = elapsed.as_secs_f64() * 1000.0;
        let row_count: usize = result.len();
        print!("{} rows in {} ms\n", row_count, ms);

        // save result to csv
        let bs_dir = env::var("BRAIN_SERVER_DIR").unwrap();
        let run_data_dir = format!("{}/run_data", bs_dir);
        let csv_path = PathBuf::from(format!(
            "{}/{}_sf{}_e2e_results.csv",
            run_data_dir,
            self.benchmark.to_lowercase(),
            self.scale
        ));

        let file_exists = csv_path.exists();

        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&csv_path)?;

        let mut wtr = csv::Writer::from_writer(file);

        if !file_exists {
            wtr.write_record(&[
                "Timestamp",
                &format!("{}_SF", self.benchmark.to_uppercase()),
                "Query_ID",
                "Random_Seed",
                "Execution_Time_ms",
                "Row_Count",
            ])?;
        }

        let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        wtr.write_record(&[
            timestamp,
            self.scale.to_string(),
            query_id.to_string(),
            query_with_partial.random_seed.to_string(),
            format!("{:.2}", ms),
            row_count.to_string(),
        ])?;

        wtr.flush()?;

        println!("Results appended to: {}", csv_path.display());

        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let opt = RunOpt::from_args();
    opt.run().await
}
