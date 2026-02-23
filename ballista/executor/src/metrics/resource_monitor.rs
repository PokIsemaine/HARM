use log::{error, info, warn};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceMetrics {
    pub timestamp: u64,
    pub cpu_usage_percent: f64,
    pub memory_used_mb: u64,
    pub memory_total_mb: u64,
    pub network_rx_bytes: u64,
    pub network_tx_bytes: u64,
    pub disk_read_bytes: u64,
    pub disk_write_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskEvent {
    pub timestamp: u64,
    pub job_id: String,
    pub stage_id: usize,
    pub task_id: usize,
    pub partition_id: usize,
    pub event_type: TaskEventType,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TaskEventType {
    TaskStarted,
    TaskCompleted,
}

pub struct ResourceMonitor {
    executor_id: String,
    is_monitoring: Arc<AtomicBool>,
    task_events: Arc<Mutex<Vec<TaskEvent>>>,
    last_task_completion_time: Arc<Mutex<Option<u64>>>,
    event_tx: mpsc::UnboundedSender<TaskEvent>,
    event_rx: Arc<Mutex<Option<mpsc::UnboundedReceiver<TaskEvent>>>>,
}

impl ResourceMonitor {
    pub fn new(executor_id: String) -> Self {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        Self {
            executor_id,
            is_monitoring: Arc::new(AtomicBool::new(false)),
            task_events: Arc::new(Mutex::new(Vec::new())),
            last_task_completion_time: Arc::new(Mutex::new(None)),
            event_tx,
            event_rx: Arc::new(Mutex::new(Some(event_rx))),
        }
    }

    pub fn start_monitoring(&self, job_id: String) {
        if self.is_monitoring.swap(true, Ordering::SeqCst) {
            warn!("Resource monitoring is already running");
            return;
        }

        info!("Starting resource monitoring for job {}", job_id);

        // Clear previous events
        {
            let mut events = self.task_events.lock().unwrap();
            events.clear();
        }
        {
            let mut last_completion = self.last_task_completion_time.lock().unwrap();
            *last_completion = None;
        }

        let executor_id = self.executor_id.clone();
        let serverless_ballista_dir = env!("SERVERLESS_BALLISTA_DIR");
        let is_monitoring = self.is_monitoring.clone();
        let task_events = self.task_events.clone();
        let event_rx = {
            let mut rx_opt = self.event_rx.lock().unwrap();
            rx_opt.take()
        };

        if let Some(mut event_rx) = event_rx {
            tokio::spawn(async move {
                let metrics_file_path =
                    PathBuf::from(serverless_ballista_dir).join("resource_monitor.jsonl");
                let mut file = match File::create(&metrics_file_path) {
                    Ok(f) => BufWriter::new(f),
                    Err(e) => {
                        error!("Failed to create metrics file: {}", e);
                        return;
                    }
                };

                let mut interval = tokio::time::interval(Duration::from_secs(1));
                let mut prev_net_stats = get_network_stats().unwrap_or_default();
                let mut prev_disk_stats = get_disk_stats().unwrap_or_default();

                while is_monitoring.load(Ordering::SeqCst) {
                    tokio::select! {
                        _ = interval.tick() => {
                            let timestamp = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap()
                                .as_secs();

                            if let Ok(metrics) = collect_resource_metrics(timestamp, &mut prev_net_stats, &mut prev_disk_stats).await {
                                if let Ok(json) = serde_json::to_string(&metrics) {
                                    if let Err(e) = writeln!(file, "{}", json) {
                                        error!("Failed to write metrics: {}", e);
                                    } else {
                                        let _ = file.flush();
                                    }
                                }
                            }
                        }
                        Some(task_event) = event_rx.recv() => {
                            // Record task event
                            {
                                let mut events = task_events.lock().unwrap();
                                events.push(task_event.clone());
                            }

                            if let Ok(json) = serde_json::to_string(&task_event) {
                                if let Err(e) = writeln!(file, "{}", json) {
                                    error!("Failed to write task event: {}", e);
                                } else {
                                    let _ = file.flush();
                                }
                            }
                        }
                    }
                }

                info!("Resource monitoring stopped for executor {}", executor_id);
            });
        }
    }

    pub fn stop_monitoring(&self) {
        self.is_monitoring.store(false, Ordering::SeqCst);
    }

    pub fn record_task_start(
        &self,
        job_id: String,
        stage_id: usize,
        task_id: usize,
        partition_id: usize,
    ) {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let event = TaskEvent {
            timestamp,
            job_id,
            stage_id,
            task_id,
            partition_id,
            event_type: TaskEventType::TaskStarted,
        };

        if let Err(e) = self.event_tx.send(event) {
            error!("Failed to send task start event: {}", e);
        }
    }

    pub fn record_task_completion(
        &self,
        job_id: String,
        stage_id: usize,
        task_id: usize,
        partition_id: usize,
    ) {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // Update last task completion time
        {
            let mut last_completion = self.last_task_completion_time.lock().unwrap();
            *last_completion = Some(timestamp);
        }

        let event = TaskEvent {
            timestamp,
            job_id,
            stage_id,
            task_id,
            partition_id,
            event_type: TaskEventType::TaskCompleted,
        };

        if let Err(e) = self.event_tx.send(event) {
            error!("Failed to send task completion event: {}", e);
        }
    }

    pub fn get_last_task_completion_time(&self) -> Option<u64> {
        *self.last_task_completion_time.lock().unwrap()
    }
}

async fn collect_resource_metrics(
    timestamp: u64,
    prev_net_stats: &mut HashMap<String, (u64, u64)>,
    prev_disk_stats: &mut HashMap<String, (u64, u64)>,
) -> Result<ResourceMetrics, Box<dyn std::error::Error>> {
    let cpu_usage = get_cpu_usage().await?;
    let (memory_used, memory_total) = get_memory_usage()?;
    let (net_rx, net_tx) = get_network_usage(prev_net_stats)?;
    let (disk_read, disk_write) = get_disk_usage(prev_disk_stats)?;

    Ok(ResourceMetrics {
        timestamp,
        cpu_usage_percent: cpu_usage,
        memory_used_mb: memory_used / 1024 / 1024,
        memory_total_mb: memory_total / 1024 / 1024,
        network_rx_bytes: net_rx,
        network_tx_bytes: net_tx,
        disk_read_bytes: disk_read,
        disk_write_bytes: disk_write,
    })
}

async fn get_cpu_usage() -> Result<f64, Box<dyn std::error::Error>> {
    let stat1 = std::fs::read_to_string("/proc/stat")?;
    tokio::time::sleep(Duration::from_millis(100)).await;
    let stat2 = std::fs::read_to_string("/proc/stat")?;

    let parse_cpu_line = |line: &str| -> Option<Vec<u64>> {
        if line.starts_with("cpu ") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() > 7 {
                return parts[1..8]
                    .iter()
                    .map(|s| s.parse::<u64>().ok())
                    .collect::<Option<Vec<u64>>>();
            }
        }
        None
    };

    let cpu1 = parse_cpu_line(&stat1.lines().next().unwrap_or("")).unwrap_or_default();
    let cpu2 = parse_cpu_line(&stat2.lines().next().unwrap_or("")).unwrap_or_default();

    if cpu1.len() >= 4 && cpu2.len() >= 4 {
        let idle1 = cpu1[3];
        let idle2 = cpu2[3];
        let total1: u64 = cpu1.iter().sum();
        let total2: u64 = cpu2.iter().sum();

        let total_diff = total2 - total1;
        let idle_diff = idle2 - idle1;

        if total_diff > 0 {
            let usage = 100.0 * (1.0 - (idle_diff as f64 / total_diff as f64));
            return Ok(usage);
        }
    }

    Ok(0.0)
}

fn get_memory_usage() -> Result<(u64, u64), Box<dyn std::error::Error>> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let mut total = 0u64;
    let mut available = 0u64;

    for line in meminfo.lines() {
        if line.starts_with("MemTotal:") {
            total = line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
                * 1024; // Convert from KB to bytes
        } else if line.starts_with("MemAvailable:") {
            available = line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0)
                * 1024; // Convert from KB to bytes
        }
    }

    let used = total - available;
    Ok((used, total))
}

fn get_network_stats() -> Result<HashMap<String, (u64, u64)>, Box<dyn std::error::Error>>
{
    let net_dev = std::fs::read_to_string("/proc/net/dev")?;
    let mut stats = HashMap::new();

    for line in net_dev.lines().skip(2) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 10 {
            if let Some(interface) = parts[0].strip_suffix(':') {
                if interface != "lo" {
                    // Ignore loopback interface
                    let rx_bytes = parts[1].parse::<u64>().unwrap_or(0);
                    let tx_bytes = parts[9].parse::<u64>().unwrap_or(0);
                    stats.insert(interface.to_string(), (rx_bytes, tx_bytes));
                }
            }
        }
    }

    Ok(stats)
}

fn get_network_usage(
    prev_stats: &mut HashMap<String, (u64, u64)>,
) -> Result<(u64, u64), Box<dyn std::error::Error>> {
    let current_stats = get_network_stats()?;
    let mut total_rx_diff = 0u64;
    let mut total_tx_diff = 0u64;

    for (interface, (curr_rx, curr_tx)) in &current_stats {
        if let Some((prev_rx, prev_tx)) = prev_stats.get(interface) {
            if curr_rx >= prev_rx && curr_tx >= prev_tx {
                total_rx_diff += curr_rx - prev_rx;
                total_tx_diff += curr_tx - prev_tx;
            }
        }
    }

    *prev_stats = current_stats;
    Ok((total_rx_diff, total_tx_diff))
}

fn get_disk_stats() -> Result<HashMap<String, (u64, u64)>, Box<dyn std::error::Error>> {
    let diskstats = std::fs::read_to_string("/proc/diskstats")?;
    let mut stats = HashMap::new();

    for line in diskstats.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 14 {
            let device = parts[2];
            // Only count major disk devices
            if device.starts_with("sd")
                || device.starts_with("nvme")
                || device.starts_with("vd")
            {
                let read_sectors = parts[5].parse::<u64>().unwrap_or(0);
                let write_sectors = parts[9].parse::<u64>().unwrap_or(0);
                // Sector size is typically 512 bytes
                let read_bytes = read_sectors * 512;
                let write_bytes = write_sectors * 512;
                stats.insert(device.to_string(), (read_bytes, write_bytes));
            }
        }
    }

    Ok(stats)
}

fn get_disk_usage(
    prev_stats: &mut HashMap<String, (u64, u64)>,
) -> Result<(u64, u64), Box<dyn std::error::Error>> {
    let current_stats = get_disk_stats()?;
    let mut total_read_diff = 0u64;
    let mut total_write_diff = 0u64;

    for (device, (curr_read, curr_write)) in &current_stats {
        if let Some((prev_read, prev_write)) = prev_stats.get(device) {
            if curr_read >= prev_read && curr_write >= prev_write {
                total_read_diff += curr_read - prev_read;
                total_write_diff += curr_write - prev_write;
            }
        }
    }

    *prev_stats = current_stats;
    Ok((total_read_diff, total_write_diff))
}
