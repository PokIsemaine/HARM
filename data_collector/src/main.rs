mod collector;
mod executor;
mod query;
mod resource_waiter;

use chrono::Local;
use clap::Parser;
use collector::{DataCollector, WorkloadConfig};
use std::{fs::OpenOptions, path::PathBuf};
use tracing_appender::non_blocking::NonBlocking;
use tracing_subscriber::fmt::writer::MakeWriterExt;

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[arg(long)]
    benchmark: String,
    #[arg(long)]
    scale: usize,
    #[arg(long)]
    partitions: usize,
    #[arg(long)]
    queries_file: PathBuf,
    #[arg(long)]
    data_source: String,
    #[arg(long)]
    instance_type: Option<String>,
    #[arg(long)]
    stage_instance_count: Option<usize>,
    #[arg(long)]
    custom_resource_config_file: Option<PathBuf>,
    #[arg(long, default_value_t = -1)]
    limit: isize,
    #[arg(long, default_value_t = 0)]
    offset: usize,
}

#[tokio::main]
async fn main() {
    // Get current timestamp
    let timestamp = Local::now().format("%Y%m%d_%H%M%S");
    let log_dir = "logs";
    let log_file_name = format!("data_collector_{}.log", timestamp);
    let log_path = PathBuf::from(log_dir).join(log_file_name);

    // Ensure log directory exists
    std::fs::create_dir_all(log_dir).unwrap();

    // Create log file and append to it
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .unwrap();

    let (non_blocking, _guard): (NonBlocking, _) = tracing_appender::non_blocking(file);

    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_target(false)
        .with_level(true)
        .with_writer(non_blocking.and(std::io::stdout))
        .init();

    tracing::info!("Log file path: {:?}", log_path);

    let args = Args::parse();
    tracing::info!("Parsed arguments: {:?}", args);
    let config = WorkloadConfig::new(
        args.benchmark,
        args.scale,
        args.partitions,
        args.queries_file,
        args.data_source,
        args.instance_type,
        args.stage_instance_count,
        args.custom_resource_config_file,
        args.limit,
        args.offset,
    );
    tracing::info!("Workload configuration: {:?}", config);
    let mut collector = DataCollector::new(config);
    collector.run().await.unwrap();
}
