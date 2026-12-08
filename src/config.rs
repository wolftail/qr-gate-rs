use std::env;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context, Result};

#[derive(Debug, Clone)]
pub struct Config {
    pub model_dir: PathBuf,
    pub workers: usize,
    pub queue_size: usize,
    pub queue_timeout: Duration,
    pub body_concurrency: usize,
    pub max_body_bytes: usize,
    pub body_timeout: Duration,
    pub threshold: f32,
    pub target_area: i32,
    pub opencv_threads: i32,
    pub dnn_fp16: bool,
    pub ncnn_threads: i32,
    pub tile_default: bool,
    pub host: String,
    pub port: u16,
    pub log_level: String,
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let default_workers = std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(4)
            .clamp(2, 16);
        let workers = env_usize("QR_WORKERS", default_workers, 1, 64)?;

        Ok(Self {
            model_dir: env::var("QR_MODEL_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("models/wechat_qrcode")),
            workers,
            queue_size: env_usize("QR_QUEUE_SIZE", workers * 2, 0, 4096)?,
            queue_timeout: Duration::from_millis(env_u64("QR_QUEUE_TIMEOUT_MS", 100, 0, 60_000)?),
            body_concurrency: env_usize("QR_BODY_CONCURRENCY", (workers * 2).max(8), 1, 4096)?,
            max_body_bytes: env_usize("QR_MAX_BODY_MB", 12, 1, 256)? * 1024 * 1024,
            body_timeout: Duration::from_secs_f64(env_f64("QR_BODY_TIMEOUT_S", 15.0, 1.0, 300.0)?),
            threshold: env_f64("QR_THRESHOLD", 0.50, 0.01, 0.99)? as f32,
            target_area: env_usize("QR_TARGET_AREA", 160_000, 256, 1_000_000)? as i32,
            opencv_threads: env_usize("QR_OPENCV_THREADS", 1, 0, 64)? as i32,
            dnn_fp16: env_bool("QR_DNN_FP16", true)?,
            ncnn_threads: env_usize("QR_NCNN_THREADS", 1, 1, 64)? as i32,
            tile_default: env_bool("QR_TILE", false)?,
            host: env::var("QR_HOST").unwrap_or_else(|_| "0.0.0.0".to_string()),
            port: env_usize("QR_PORT", 8080, 1, 65_535)? as u16,
            log_level: env::var("QR_LOG_LEVEL").unwrap_or_else(|_| "info".to_string()),
        })
    }
}

fn env_usize(name: &str, default: usize, lo: usize, hi: usize) -> Result<usize> {
    let Some(raw) = env::var_os(name) else {
        return Ok(default);
    };
    let raw = raw.to_string_lossy();
    if raw.is_empty() {
        return Ok(default);
    }
    let value: usize = raw
        .parse()
        .with_context(|| format!("{name} must be an integer, got {raw:?}"))?;
    if !(lo..=hi).contains(&value) {
        bail!("{name} must be in [{lo}, {hi}], got {value}");
    }
    Ok(value)
}

fn env_u64(name: &str, default: u64, lo: u64, hi: u64) -> Result<u64> {
    Ok(env_usize(name, default as usize, lo as usize, hi as usize)? as u64)
}

fn env_f64(name: &str, default: f64, lo: f64, hi: f64) -> Result<f64> {
    let Some(raw) = env::var_os(name) else {
        return Ok(default);
    };
    let raw = raw.to_string_lossy();
    if raw.is_empty() {
        return Ok(default);
    }
    let value: f64 = raw
        .parse()
        .with_context(|| format!("{name} must be a number, got {raw:?}"))?;
    if !(lo..=hi).contains(&value) {
        bail!("{name} must be in [{lo}, {hi}], got {value}");
    }
    Ok(value)
}

fn env_bool(name: &str, default: bool) -> Result<bool> {
    let Some(raw) = env::var_os(name) else {
        return Ok(default);
    };
    let raw = raw.to_string_lossy();
    if raw.is_empty() {
        return Ok(default);
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("{name} must be a boolean, got {raw:?}"),
    }
}
