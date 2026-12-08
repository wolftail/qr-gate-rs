mod api;
mod config;
mod detector;
mod engine;
mod metrics;
#[cfg(feature = "ncnn")]
mod ncnn_backend;

use std::fs::{self, OpenOptions};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::Parser;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing_subscriber::EnvFilter;

use crate::api::AppState;
use crate::config::Config;
use crate::engine::Engine;
use crate::metrics::Metrics;

#[derive(Debug, Parser)]
#[command(
    name = "qr-gate",
    version,
    about = "Rust QR code detection/decoding service"
)]
struct Cli {
    /// TOML config file. Defaults to ./qr-gate.toml if present.
    #[arg(short = 'c', long, env = "QR_CONFIG")]
    config: Option<std::path::PathBuf>,

    /// Stay in the foreground (do not daemonize).
    #[arg(short = 'f', long)]
    foreground: bool,

    /// Print the effective configuration and exit.
    #[arg(long)]
    check: bool,
}

fn main() -> Result<()> {
    // Guard against decompression bombs even when the header parser cannot
    // recognise the format.  The detector also checks dimensions itself.
    std::env::set_var("OPENCV_IO_MAX_IMAGE_PIXELS", "64000000");

    let cli = Cli::parse();
    let mut config = Config::load(cli.config.as_deref())?;
    if cli.foreground {
        config.daemon = false;
    }

    if cli.check {
        println!("{config:#?}");
        return Ok(());
    }

    if config.daemon {
        daemonize(&config)?;
    }
    init_tracing(&config)?;

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("create tokio runtime")?;
    runtime.block_on(run(config))
}

async fn run(config: Config) -> Result<()> {
    let daemon = config.daemon;
    let pid_file = config.pid_file.clone();
    let result = run_inner(config).await;
    if daemon {
        let _ = fs::remove_file(&pid_file);
    }
    result
}

async fn run_inner(config: Config) -> Result<()> {
    let config = Arc::new(config);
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
        daemon = config.daemon,
        "listening"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    engine.shutdown();
    tracing::info!("detector workers stopped");
    Ok(())
}

fn init_tracing(config: &Config) -> Result<()> {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(config.log_level.clone()));
    tracing_subscriber::fmt().with_env_filter(filter).init();
    Ok(())
}

#[cfg(unix)]
fn daemonize(config: &Config) -> Result<()> {
    use daemonize::Daemonize;

    ensure_parent(&config.log_file)?;
    ensure_parent(&config.pid_file)?;

    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&config.log_file)
        .with_context(|| format!("open log file {}", config.log_file.display()))?;
    let stdout = log.try_clone().context("clone log file handle")?;
    let cwd = std::env::current_dir().context("get current directory")?;

    Daemonize::new()
        .pid_file(&config.pid_file)
        .working_directory(&cwd)
        .umask(0o027)
        .stdout(stdout)
        .stderr(log)
        .start()
        .context("daemonize")
}

#[cfg(not(unix))]
fn daemonize(_config: &Config) -> Result<()> {
    anyhow::bail!("daemon mode is only supported on Unix; use --foreground")
}

fn ensure_parent(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create directory {}", parent.display()))?;
        }
    }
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
