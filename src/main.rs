mod api;
mod config;
mod detector;
mod engine;
mod metrics;
#[cfg(feature = "ncnn")]
mod ncnn_backend;

use std::sync::Arc;

use anyhow::Result;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing_subscriber::EnvFilter;

use crate::api::AppState;
use crate::config::Config;
use crate::engine::Engine;
use crate::metrics::Metrics;

#[tokio::main]
async fn main() -> Result<()> {
    // Guard against decompression bombs even when the header parser cannot
    // recognise the format.  The detector also checks dimensions itself.
    std::env::set_var("OPENCV_IO_MAX_IMAGE_PIXELS", "64000000");

    let config = Arc::new(Config::from_env()?);
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(config.log_level.clone()));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let metrics = Arc::new(Metrics::default());
    let engine = Arc::new(Engine::start(&config, metrics.clone())?);
    let state = AppState {
        engine: engine.clone(),
        config: config.clone(),
        metrics: metrics.clone(),
        body_gate: Arc::new(Semaphore::new(config.body_concurrency)),
    };
    let app = api::router(state);

    let address = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&address).await?;
    tracing::info!(
        address = %address,
        workers = config.workers,
        queue = config.queue_size,
        "listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    engine.shutdown();
    tracing::info!("detector workers stopped");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("install SIGTERM handler");
        tokio::select! {
            _ = ctrl_c => {},
            _ = terminate.recv() => {},
        }
    }

    #[cfg(not(unix))]
    {
        ctrl_c.await;
    }
}
