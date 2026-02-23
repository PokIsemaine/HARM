use serde::Deserialize;
use std::{fs, path::PathBuf};

use crate::query::Query;

#[derive(Debug, Clone)]
pub struct WorkloadConfig {
    pub benchmark_type: String,
    pub scale: usize,
    pub partitions: usize,
    pub data_source: String,
    pub instance_type: Option<String>,
    pub stage_instance_count: Option<usize>,
    pub custom_resource_config_file: Option<PathBuf>,
    pub queries: Vec<Query>,
}

impl WorkloadConfig {
    pub fn new(
        benchmark_type: String,
        scale: usize,
        partitions: usize,
        queries_file: PathBuf,
        data_source: String,
        instance_type: Option<String>,
        stage_instance_count: Option<usize>,
        custom_resource_config_file: Option<PathBuf>,
        limit: isize,
        offset: usize,
    ) -> Self {
        let queries = Self::read_queries_from_file(
            &queries_file,
            &benchmark_type,
            scale,
            limit,
            offset,
        );
        Self {
            benchmark_type,
            scale,
            partitions,
            data_source,
            instance_type,
            stage_instance_count,
            custom_resource_config_file,
            queries,
        }
    }

    fn read_queries_from_file(
        path: &PathBuf,
        benchmark: &str,
        scale: usize,
        limit: isize,
        offset: usize,
    ) -> Vec<Query> {
        let content = fs::read_to_string(path).expect("failed to read queries file");
        let data: serde_json::Value =
            serde_json::from_str(&content).expect("invalid JSON format");
        let raw_queries = data["queries"].as_array().expect("queries field missing");

        raw_queries
            .iter()
            .filter_map(|item| {
                let parse_result =
                    serde_json::from_value::<QueryWithPartial>(item.clone());
                match parse_result {
                    Ok(raw) => Some(raw),
                    Err(e) => {
                        tracing::error!("Failed to parse query: {}", e);
                        None
                    }
                }
            })
            .map(|raw| Query {
                id: raw.id,
                benchmark: benchmark.to_string(),
                scale,
                random_seed: raw.random_seed,
                query_id: raw.query_id,
                sql: raw.sql,
            })
            .skip(offset)
            .take(if limit > 0 {
                limit as usize
            } else {
                usize::MAX
            })
            .collect()
    }

    pub fn benchmark_name(&self) -> String {
        let resource_config_name = match (
            &self.instance_type,
            self.stage_instance_count,
            &self.custom_resource_config_file,
        ) {
            (Some(t), Some(c), Some(crc_file_path)) => {
                let crc_name = crc_file_path.file_stem().unwrap().to_string_lossy();
                format!("T{}_C{}_CRC{}", t, c, crc_name)
            }
            (Some(t), Some(c), None) => format!("T{}_C{}", t, c),
            (None, None, Some(crc_file_path)) => {
                let crc_name = crc_file_path.file_stem().unwrap().to_string_lossy();
                format!("CRC{}", crc_name)
            }
            _ => {
                tracing::warn!("Using unknown resource configuration name");
                format!("UNKNOWN")
            }
        };

        format!(
            "{}_SF{}_P{}_{}",
            self.benchmark_type, self.scale, self.partitions, resource_config_name
        )
    }

    pub fn query_batches(&self, batch_size: usize) -> impl Iterator<Item = Vec<Query>> {
        self.queries.chunks(batch_size).map(|chunk| chunk.to_vec())
    }
}

#[derive(Debug, Deserialize)]
struct QueryWithPartial {
    pub id: usize,
    pub query_id: usize,
    pub random_seed: usize,
    pub sql: String,
}
