use std::sync::Arc;

use crate::collector::config::WorkloadConfig;
use crate::executor::{RunOptions, run_sql};
use crate::query::Query;
use crate::resource_waiter::{ResourceWaiter, extract_job_id_from_error};
use tracing::{error, info};

pub struct DataCollector {
    config: WorkloadConfig,
    resource_waiter: Arc<ResourceWaiter>,
}

impl DataCollector {
    pub fn new(config: WorkloadConfig) -> Self {
        Self {
            config,
            resource_waiter: Arc::new(ResourceWaiter::new()),
        }
    }

    pub async fn run(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        // Clone Arc for async tasks
        let resource_waiter = Arc::clone(&self.resource_waiter);
        tokio::spawn(async move {
            let _ = resource_waiter.start_monitoring().await;
        });

        // First collect all batches to avoid borrow conflicts
        // TODO(fix) batch size set to 1, process queries one by one, later support concurrent processing
        let all_batches: Vec<Vec<Query>> = self.config.query_batches(1).collect();

        for batch in all_batches {
            let mut futures = Vec::new();

            for query in batch {
                // Clone necessary config data
                let resource_waiter_clone = Arc::clone(&self.resource_waiter);

                let future =
                    Self::send_query(query, self.config.clone(), resource_waiter_clone);
                futures.push(future);
            }

            futures::future::join_all(futures).await;
        }
        Ok(())
    }

    // Change send_query to static method to avoid self borrow issue
    async fn send_query(
        query: Query,
        config: WorkloadConfig,
        resource_waiter: Arc<ResourceWaiter>,
    ) -> Result<(), Box<dyn std::error::Error>> {
        tracing::info!("Sending query: {}", query.query_name());
        let options = RunOptions::new(
            std::env::var("SCHEDULER_HOST").unwrap_or_else(|_| "localhost".to_string()),
            50050,
            config.benchmark_type.clone(),
            config.benchmark_name(),
            config.scale as u64,
            config.partitions as u64,
            config.instance_type.clone(),
            config.stage_instance_count.map(|c| c as u64),
            config.custom_resource_config_file.clone(),
            config.data_source.clone(),
            query.clone(),
            "prepare".to_string(),
        );

        info!("Preparing query: {}", query.query_name());
        let result = run_sql(&options, "".to_string()).await;
        if let Err(e) = result {
            if let Some(job_id) = extract_job_id_from_error(&e.message()) {
                info!("Extracted job_id from error: {}", job_id);
                // Use cloned resource_waiter
                if let Err(e) = resource_waiter.wait_for_job_ready(&job_id).await {
                    error!("Failed to wait for resources: {}", e);
                    return Err(e);
                } else {
                    info!("Resources are ready for job: {}", job_id);
                }
            }
        }

        let mut collect_options = options;
        collect_options.submit_mode = "collect".to_string();
        info!("Collecting query: {}", query.query_name());
        let submit_timestamp = chrono::Local::now().format("%Y%m%d_%H%M%S").to_string();
        let result = run_sql(&collect_options, submit_timestamp).await;
        if let Err(e) = result {
            error!(
                "Failed to collect results for query {}: {}",
                query.query_name(),
                e
            );
            return Err(Box::new(e));
        }
        Ok(())
    }
}
