use axum::http::StatusCode;
use axum::response::IntoResponse;
use tokio::fs::File;
use tokio::io::AsyncReadExt;

pub async fn resource_monitor_handler() -> impl IntoResponse {
    // Compose the file path using env! macro
    let dir = env!("SERVERLESS_BALLISTA_DIR");
    let file_path = format!("{}/resource_monitor.jsonl", dir);

    match File::open(&file_path).await {
        Ok(mut file) => {
            let mut contents = Vec::new();
            if let Err(e) = file.read_to_end(&mut contents).await {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed to read file: {}", e),
                );
            }
            (
                StatusCode::OK,
                String::from_utf8_lossy(&contents).to_string(),
            )
        }
        Err(e) => (StatusCode::NOT_FOUND, format!("File not found: {}", e)),
    }
}
