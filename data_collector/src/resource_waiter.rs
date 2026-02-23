use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use ballista_core::error::Result as BallistaResult;
use ballista_core::serde::brain_server_pb::ReallocInstanceRequest;
use ballista_core::serde::brain_server_pb::brain_server_client::BrainServerClient;
use ballista_core::utils::create_grpc_client_connection;

#[derive(Debug, Deserialize)]
struct AllocRecord {
    timestamp: u64,
    job_id: String,
    stage_id: u32,
    instance_id: String,
}

#[derive(Debug, Deserialize)]
struct RegisterRecord {
    timestamp: u64,
    instance_id: String,
    executor_id: String,
}

#[derive(Debug, Deserialize)]
struct NeedVmCountRecord {
    job_id: String,
    vm_count: u32,
}

pub struct ResourceWaiter {
    // Internal mutability - wrap fields that need mutable state in Mutex
    inner: Mutex<ResourceWaiterInner>,
}

struct ResourceWaiterInner {
    alloc_notify_file: String,
    register_notify_file: String,
    need_vm_count_notify_file: String,
    poll_interval: Duration,
    // Track number of lines read
    alloc_last_line: usize,
    register_last_line: usize,
    need_vm_count_last_line: usize,
    // State in memory
    job_allocations: HashMap<String, HashMap<u32, HashSet<String>>>, // job_id -> stage_id -> instance_ids
    registered_instances: HashSet<String>, // Registered instance IDs
    job_need_vm_counts: HashMap<String, u32>, // job_id -> need_vm_count
    instance_allocation_times: HashMap<String, HashMap<u32, HashMap<String, u64>>>, // job_id -> stage_id -> instance_id -> timestamp
    brain_server_addr: String,
    // Track stages being reallocated to avoid duplicate calls
    reallocating_stages: HashMap<String, HashSet<u32>>, // job_id -> stage_ids
}

impl ResourceWaiter {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(ResourceWaiterInner {
                alloc_notify_file: "/tmp/alloc_notify.csv".to_string(),
                register_notify_file: "/tmp/register_notify.csv".to_string(),
                need_vm_count_notify_file: "/tmp/need_vm_count_notify.csv".to_string(),
                poll_interval: Duration::from_secs(2),
                alloc_last_line: 0,
                register_last_line: 0,
                need_vm_count_last_line: 0,
                job_allocations: HashMap::new(),
                registered_instances: HashSet::new(),
                job_need_vm_counts: HashMap::new(),
                instance_allocation_times: HashMap::new(),
                brain_server_addr: "localhost:60061".to_string(),
                reallocating_stages: HashMap::new(),
            }),
        }
    }

    // Changed method signature: from &mut self to &self
    pub async fn start_monitoring(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.load_existing_data().await?;

        loop {
            let poll_interval = {
                let inner = self.inner.lock().await;
                inner.poll_interval
            };

            self.check_new_data().await?;
            tokio::time::sleep(poll_interval).await;
        }
    }

    // Changed method signature: from &mut self to &self
    pub async fn wait_for_job_ready(
        &self,
        job_id: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        info!("Waiting for job {} to be ready", job_id);

        loop {
            if self.check_job_resources_ready(job_id).await {
                info!("All resources are ready for job: {}", job_id);
                self.cleanup_reallocating_stages(job_id).await;
                return Ok(());
            }

            let poll_interval = {
                let inner = self.inner.lock().await;
                inner.poll_interval
            };

            debug!("Resources not ready yet for job: {}, waiting...", job_id);
            tokio::time::sleep(poll_interval).await;
        }
    }

    async fn load_existing_data(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mut inner = self.inner.lock().await;

        // Load existing allocation data
        if let Ok(file) = File::open(&inner.alloc_notify_file) {
            let mut reader = csv::ReaderBuilder::new()
                .has_headers(true)
                .from_reader(file);
            let mut line_count = 0;

            for result in reader.deserialize() {
                line_count += 1;
                let record: AllocRecord = result?;

                // Save allocation info
                inner
                    .job_allocations
                    .entry(record.job_id.clone())
                    .or_insert_with(HashMap::new)
                    .entry(record.stage_id)
                    .or_insert_with(HashSet::new)
                    .insert(record.instance_id.clone());

                // Save timestamp info
                inner
                    .instance_allocation_times
                    .entry(record.job_id.clone())
                    .or_insert_with(HashMap::new)
                    .entry(record.stage_id)
                    .or_insert_with(HashMap::new)
                    .insert(record.instance_id.clone(), record.timestamp);
            }
            inner.alloc_last_line = line_count;
        }

        // Load existing registration data
        if let Ok(file) = File::open(&inner.register_notify_file) {
            let mut reader = csv::ReaderBuilder::new()
                .has_headers(true)
                .from_reader(file);
            let mut line_count = 0;

            for result in reader.deserialize() {
                line_count += 1;
                let record: RegisterRecord = result?;
                inner.registered_instances.insert(record.instance_id);
            }
            inner.register_last_line = line_count;
        }

        // Load existing VM count requirement data
        if let Ok(file) = File::open(&inner.need_vm_count_notify_file) {
            let mut reader = csv::ReaderBuilder::new()
                .has_headers(true)
                .from_reader(file);
            let mut line_count = 0;

            for result in reader.deserialize() {
                line_count += 1;
                let record: NeedVmCountRecord = result?;
                inner
                    .job_need_vm_counts
                    .insert(record.job_id, record.vm_count);
            }
            inner.need_vm_count_last_line = line_count;
        }

        Ok(())
    }

    async fn check_new_data(&self) -> Result<(), Box<dyn std::error::Error>> {
        // Check new allocation data
        self.check_new_alloc_data().await?;

        // Check new registration data
        self.check_new_register_data().await?;

        // Check new VM count requirement data
        self.check_new_need_vm_count_data().await?;

        Ok(())
    }

    async fn check_new_alloc_data(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mut inner = self.inner.lock().await;

        debug!("check_new_alloc_data from line {}", inner.alloc_last_line);
        if let Ok(file) = File::open(&inner.alloc_notify_file) {
            let reader = BufReader::new(file);
            let lines: Vec<String> = reader.lines().collect::<Result<Vec<_>, _>>()?;

            if lines.len() > inner.alloc_last_line {
                let new_lines = &lines[inner.alloc_last_line..];

                for line in new_lines {
                    if line.trim().is_empty() || line.starts_with("timestamp") {
                        continue;
                    }
                    let fields: Vec<&str> = line.split(',').collect();
                    if fields.len() != 4 {
                        continue;
                    }
                    let record = AllocRecord {
                        timestamp: fields[0].parse().unwrap_or(0),
                        job_id: fields[1].to_string(),
                        stage_id: fields[2].parse().unwrap_or(0),
                        instance_id: fields[3].to_string(),
                    };
                    debug!(
                        "New allocation: job={}, stage={}, instance={}, timestamp={}",
                        record.job_id,
                        record.stage_id,
                        record.instance_id,
                        record.timestamp
                    );

                    // Save allocation info
                    inner
                        .job_allocations
                        .entry(record.job_id.clone())
                        .or_insert_with(HashMap::new)
                        .entry(record.stage_id)
                        .or_insert_with(HashSet::new)
                        .insert(record.instance_id.clone());

                    // Save timestamp info
                    inner
                        .instance_allocation_times
                        .entry(record.job_id.clone())
                        .or_insert_with(HashMap::new)
                        .entry(record.stage_id)
                        .or_insert_with(HashMap::new)
                        .insert(record.instance_id.clone(), record.timestamp);
                }

                inner.alloc_last_line = lines.len();
            }
        }

        Ok(())
    }

    async fn check_new_register_data(&self) -> Result<(), Box<dyn std::error::Error>> {
        let mut inner = self.inner.lock().await;

        debug!(
            "check_new_register_data from line {}",
            inner.register_last_line
        );
        if let Ok(file) = File::open(&inner.register_notify_file) {
            let reader = BufReader::new(file);
            let lines: Vec<String> = reader.lines().collect::<Result<Vec<_>, _>>()?;

            if lines.len() > inner.register_last_line {
                let new_lines = &lines[inner.register_last_line..];
                for line in new_lines {
                    if line.trim().is_empty() || line.starts_with("timestamp") {
                        continue;
                    }
                    let fields: Vec<&str> = line.split(',').collect();
                    if fields.len() != 3 {
                        continue;
                    }
                    let record = RegisterRecord {
                        timestamp: fields[0].parse().unwrap_or(0),
                        instance_id: fields[1].to_string(),
                        executor_id: fields[2].to_string(),
                    };
                    debug!(
                        "New registration: instance={}, executor={}",
                        record.instance_id, record.executor_id
                    );
                    inner
                        .registered_instances
                        .insert(record.instance_id.clone());
                }
                inner.register_last_line = lines.len();
            }
        }
        Ok(())
    }

    async fn check_new_need_vm_count_data(
        &self,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut inner = self.inner.lock().await;

        debug!(
            "check_new_need_vm_count_data from line {}",
            inner.need_vm_count_last_line
        );
        if let Ok(file) = File::open(&inner.need_vm_count_notify_file) {
            let reader = BufReader::new(file);
            let lines: Vec<String> = reader.lines().collect::<Result<Vec<_>, _>>()?;

            if lines.len() > inner.need_vm_count_last_line {
                let new_lines = &lines[inner.need_vm_count_last_line..];
                for line in new_lines {
                    if line.trim().is_empty() || line.starts_with("job_id") {
                        continue;
                    }
                    let fields: Vec<&str> = line.split(',').collect();
                    if fields.len() != 2 {
                        continue;
                    }
                    let record = NeedVmCountRecord {
                        job_id: fields[0].to_string(),
                        vm_count: fields[1].parse().unwrap_or(0),
                    };
                    debug!(
                        "New VM count requirement: job={}, vm_count={}",
                        record.job_id, record.vm_count
                    );
                    inner
                        .job_need_vm_counts
                        .insert(record.job_id.clone(), record.vm_count);
                }
                inner.need_vm_count_last_line = lines.len();
            }
        }
        Ok(())
    }

    async fn check_job_resources_ready(&self, job_id: &str) -> bool {
        let mut inner = self.inner.lock().await;

        // 1. First check if there are VM count requirement records
        let required_vm_count = match inner.job_need_vm_counts.get(job_id) {
            Some(count) => *count,
            None => {
                debug!("Job {} - VM count requirement not found", job_id);
                return false;
            }
        };

        // 2. Check if allocated instances exist
        let job_stages = match inner.job_allocations.get(job_id) {
            Some(stages) => stages.clone(), // Clone to avoid borrow conflicts
            None => {
                debug!(
                    "Job {} - No allocations found (need {})",
                    job_id, required_vm_count
                );
                return false;
            }
        };

        // 3. Get current timestamp (milliseconds)
        let current_timestamp_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        // 4. Count allocation and registration for each stage, also check for timeout
        let mut allocated_instances = HashSet::new();
        let mut total_registered = 0;
        let mut stages_to_reallocate = Vec::new();

        let mut progress_output = format!("Job {} - Stage details:\n", job_id);
        for (stage_id, instance_ids) in &job_stages {
            let stage_allocated = instance_ids.len();
            let mut stage_registered = 0;
            let mut stage_timeout_instances = Vec::new();

            for instance_id in instance_ids {
                allocated_instances.insert(instance_id.clone());

                if inner.registered_instances.contains(instance_id) {
                    stage_registered += 1;
                    total_registered += 1;
                } else {
                    // Check if this instance has timed out
                    if let Some(alloc_timestamp_ms) =
                        Self::get_instance_allocation_time_inner(
                            &inner,
                            job_id,
                            *stage_id,
                            instance_id,
                        )
                    {
                        let elapsed_time_seconds =
                            current_timestamp_ms.saturating_sub(alloc_timestamp_ms);

                        if elapsed_time_seconds > 60 {
                            // More than 60 seconds (1 minute)
                            stage_timeout_instances.push(instance_id.clone());
                            warn!(
                                "Job {} Stage {} - Instance {} allocated but not registered for {} seconds (allocated at: {} ms, current: {} ms)",
                                job_id,
                                stage_id,
                                instance_id,
                                elapsed_time_seconds,
                                alloc_timestamp_ms,
                                current_timestamp_ms
                            );
                        } else {
                            debug!(
                                "Job {} Stage {} - Instance {} waiting for {} seconds",
                                job_id, stage_id, instance_id, elapsed_time_seconds
                            );
                        }
                    }
                }
            }

            progress_output.push_str(&format!(
                "  Stage {}: {}/{} registered",
                stage_id, stage_registered, stage_allocated
            ));

            // Check if this stage has timeout instances and is not being reallocated
            if !stage_timeout_instances.is_empty() {
                let is_reallocating = inner
                    .reallocating_stages
                    .get(job_id)
                    .map(|stages| stages.contains(stage_id))
                    .unwrap_or(false);

                if is_reallocating {
                    progress_output.push_str(" (Reallocating in progress)");
                } else {
                    progress_output.push_str(&format!(
                        " (Timeout instances: {})",
                        stage_timeout_instances.join(", ")
                    ));
                    stages_to_reallocate.push(*stage_id);
                }
            }
            progress_output.push('\n');
        }

        let total_allocated = allocated_instances.len();

        // 5. Show overall progress
        progress_output.push_str(&format!(
            "Job {} - Total: Allocated {}/{}, Registered {}/{}\n",
            job_id, total_allocated, required_vm_count, total_registered, total_allocated
        ));

        info!("{}", progress_output);

        // 6. If stages need reallocation are found, request reallocation
        if !stages_to_reallocate.is_empty() {
            let brain_server_addr = inner.brain_server_addr.clone();

            for stage_id in stages_to_reallocate {
                // Mark this stage as being reallocated
                inner
                    .reallocating_stages
                    .entry(job_id.to_string())
                    .or_insert_with(HashSet::new)
                    .insert(stage_id);

                // Remove allocated
                if let Some(stages) = inner.job_allocations.get_mut(job_id) {
                    stages.remove(&stage_id);
                }
                if let Some(stage_times) = inner.instance_allocation_times.get_mut(job_id)
                {
                    stage_times.remove(&stage_id);
                }

                warn!(
                    "Requesting reallocation for job {} stage {} due to timeout instances",
                    job_id, stage_id
                );

                let job_id_clone = job_id.to_string();
                let brain_server_addr_clone = brain_server_addr.clone();

                tokio::spawn(async move {
                    if let Err(e) = Self::call_brain_server_realloc(
                        &brain_server_addr_clone,
                        &job_id_clone,
                        stage_id,
                    )
                    .await
                    {
                        warn!(
                            "Failed to call brain_server realloc for job {} stage {}: {}",
                            job_id_clone, stage_id, e
                        );
                    }
                });
            }

            info!(
                "Job {} - Timeout detected, waiting for reallocation",
                job_id
            );
            return false;
        }

        // 7. Check if completed
        if total_allocated != required_vm_count as usize {
            return false;
        }

        if total_registered != total_allocated {
            return false;
        }

        info!("Job {} - All resources ready!", job_id);
        true
    }

    // Get instance allocation time (millisecond timestamp) - internal helper method
    fn get_instance_allocation_time_inner(
        inner: &ResourceWaiterInner,
        job_id: &str,
        stage_id: u32,
        instance_id: &str,
    ) -> Option<u64> {
        inner
            .instance_allocation_times
            .get(job_id)?
            .get(&stage_id)?
            .get(instance_id)
            .copied()
    }

    // Call brain_server's ReallocInstance method
    async fn call_brain_server_realloc(
        brain_server_addr: &str,
        job_id: &str,
        stage_id: u32,
    ) -> BallistaResult<()> {
        let brain_server_url = format!("http://{}", brain_server_addr);
        info!(
            "Calling brain_server ReallocInstance for job {} stage {} at {}",
            job_id, stage_id, brain_server_url
        );
        let connection = create_grpc_client_connection(brain_server_url).await?;
        let mut client = BrainServerClient::new(connection);

        let request = tonic::Request::new(ReallocInstanceRequest {
            job_id: job_id.to_string(),
            stage_id: stage_id as i32,
            reason: "Executor registration timeout after instance allocation".to_string(),
        });

        let response = client.realloc_instance(request).await.map_err(|e| {
            ballista_core::error::BallistaError::General(format!(
                "gRPC call failed: {}",
                e
            ))
        })?;

        let result = response.into_inner();
        if result.status == "success" {
            info!(
                "Successfully requested reallocation for job_id: {}, stage_id: {}",
                job_id, stage_id
            );
        } else {
            warn!(
                "Failed to request reallocation for job_id: {}, stage_id: {}, status: {}",
                job_id, stage_id, result.status
            );
        }

        Ok(())
    }

    async fn cleanup_reallocating_stages(&self, job_id: &str) {
        let mut inner = self.inner.lock().await;

        // First clone the data needed to avoid borrow conflicts
        let job_stages = inner.job_allocations.get(job_id).cloned();
        let registered_instances = inner.registered_instances.clone();

        if let Some(job_stages) = job_stages {
            if let Some(reallocating_stages) = inner.reallocating_stages.get_mut(job_id) {
                let mut stages_to_remove = Vec::new();

                for &stage_id in reallocating_stages.iter() {
                    if let Some(instance_ids) = job_stages.get(&stage_id) {
                        // Check if all instances in this stage are registered
                        let all_registered = instance_ids.iter().all(|instance_id| {
                            registered_instances.contains(instance_id)
                        });

                        if all_registered {
                            stages_to_remove.push(stage_id);
                        }
                    }
                }

                for stage_id in stages_to_remove {
                    reallocating_stages.remove(&stage_id);
                    info!(
                        "Job {} Stage {} - Removed from reallocating list (all instances registered)",
                        job_id, stage_id
                    );
                }

                // If this job no longer has stages being reallocated, clean up the entire entry
                if reallocating_stages.is_empty() {
                    inner.reallocating_stages.remove(job_id);
                }
            }
        }
    }
}

pub fn extract_job_id_from_error(error_msg: &str) -> Option<String> {
    // Extract job_id from error message format
    // Example: "Execution error: Job UxTSTSN failed: Cancelled"
    error_msg
        .split("Job ")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .map(|s| s.to_string())
}
