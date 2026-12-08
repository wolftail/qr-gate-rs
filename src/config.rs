use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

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
    pub daemon: bool,
    pub pid_file: PathBuf,
    pub log_file: PathBuf,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
    model_dir: Option<PathBuf>,
    workers: Option<usize>,
    queue_size: Option<usize>,
    queue_timeout_ms: Option<u64>,
    body_concurrency: Option<usize>,
    max_body_mb: Option<usize>,
    body_timeout_s: Option<f64>,
    threshold: Option<f32>,
    target_area: Option<i32>,
    opencv_threads: Option<i32>,
    dnn_fp16: Option<bool>,
    ncnn_threads: Option<i32>,
    tile: Option<bool>,
    host: Option<String>,
    port: Option<u16>,
    log_level: Option<String>,
    daemon: Option<bool>,
    pid_file: Option<PathBuf>,
    log_file: Option<PathBuf>,
}

impl Config {
    /// Load defaults + environment, then overlay an optional TOML file.
    ///
    /// Search order:
    /// 1. explicit path (CLI `--config` / `QR_CONFIG`)
    /// 2. `qr-gate.toml` in the current directory, if it exists
    /// 3. no file, defaults + environment variables
    pub fn load(explicit: Option<&Path>) -> Result<Self> {
        let mut config = Self::from_env()?;

        let path = match explicit {
            Some(path) => Some(path.to_path_buf()),
            None => {
                let default = PathBuf::from("qr-gate.toml");
                default.is_file().then_some(default)
            }
        };

        if let Some(path) = path {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("read config file {}", path.display()))?;
            let file: FileConfig = toml::from_str(&raw)
                .with_context(|| format!("parse config file {}", path.display()))?;
            config.apply_file(file)?;
        }
        config.validate()?;
        Ok(config)
    }

    fn from_env() -> Result<Self> {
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
            port: env_usize("QR_PORT", 18080, 1, 65_535)? as u16,
            log_level: env::var("QR_LOG_LEVEL").unwrap_or_else(|_| "info".to_string()),
            daemon: env_bool("QR_DAEMON", true)?,
            pid_file: env::var("QR_PID_FILE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("qr-gate.pid")),
            log_file: env::var("QR_LOG_FILE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("qr-gate.log")),
        })
    }

    fn apply_file(&mut self, file: FileConfig) -> Result<()> {
        let workers_overridden = file.workers.is_some();

        if let Some(value) = file.model_dir {
            self.model_dir = value;
        }
        if let Some(value) = file.workers {
            self.workers = value;
        }
        if let Some(value) = file.queue_size {
            self.queue_size = value;
        } else if workers_overridden && env::var_os("QR_QUEUE_SIZE").is_none() {
            self.queue_size = self.workers * 2;
        }
        if let Some(value) = file.queue_timeout_ms {
            self.queue_timeout = Duration::from_millis(value);
        }
        if let Some(value) = file.body_concurrency {
            self.body_concurrency = value;
        } else if workers_overridden && env::var_os("QR_BODY_CONCURRENCY").is_none() {
            self.body_concurrency = (self.workers * 2).max(8);
        }
        if let Some(value) = file.max_body_mb {
            self.max_body_bytes = value * 1024 * 1024;
        }
        if let Some(value) = file.body_timeout_s {
            self.body_timeout = Duration::from_secs_f64(value);
        }
        if let Some(value) = file.threshold {
            self.threshold = value;
        }
        if let Some(value) = file.target_area {
            self.target_area = value;
        }
        if let Some(value) = file.opencv_threads {
            self.opencv_threads = value;
        }
        if let Some(value) = file.dnn_fp16 {
            self.dnn_fp16 = value;
        }
        if let Some(value) = file.ncnn_threads {
            self.ncnn_threads = value;
        }
        if let Some(value) = file.tile {
            self.tile_default = value;
        }
        if let Some(value) = file.host {
            self.host = value;
        }
        if let Some(value) = file.port {
            self.port = value;
        }
        if let Some(value) = file.log_level {
            self.log_level = value;
        }
        if let Some(value) = file.daemon {
            self.daemon = value;
        }
        if let Some(value) = file.pid_file {
            self.pid_file = value;
        }
        if let Some(value) = file.log_file {
            self.log_file = value;
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        if !(1..=64).contains(&self.workers) {
            bail!("workers must be in [1, 64], got {}", self.workers);
        }
        if self.queue_size > 4096 {
            bail!("queue_size must be <= 4096, got {}", self.queue_size);
        }
        if !(1..=4096).contains(&self.body_concurrency) {
            bail!(
                "body_concurrency must be in [1, 4096], got {}",
                self.body_concurrency
            );
        }
        if !(1..=256 * 1024 * 1024).contains(&self.max_body_bytes) {
            bail!("max_body_mb must be in [1, 256]");
        }
        if self.body_timeout < Duration::from_secs(1)
            || self.body_timeout > Duration::from_secs(300)
        {
            bail!("body_timeout_s must be in [1, 300]");
        }
        if self.queue_timeout > Duration::from_secs(60) {
            bail!("queue_timeout_ms must be <= 60000");
        }
        if !(0.01..=0.99).contains(&self.threshold) {
            bail!("threshold must be in [0.01, 0.99], got {}", self.threshold);
        }
        if !(256..=1_000_000).contains(&self.target_area) {
            bail!(
                "target_area must be in [256, 1000000], got {}",
                self.target_area
            );
        }
        if !(0..=64).contains(&self.opencv_threads) {
            bail!(
                "opencv_threads must be in [0, 64], got {}",
                self.opencv_threads
            );
        }
        if !(1..=64).contains(&self.ncnn_threads) {
            bail!("ncnn_threads must be in [1, 64], got {}", self.ncnn_threads);
        }
        if self.host.is_empty() {
            bail!("host must not be empty");
        }
        if self.port == 0 {
            bail!("port must be >= 1");
        }
        if self.pid_file.as_os_str().is_empty() {
            bail!("pid_file must not be empty");
        }
        if self.log_file.as_os_str().is_empty() {
            bail!("log_file must not be empty");
        }
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_partial_toml() {
        let file: FileConfig = toml::from_str(
            r#"
            port = 18080
            workers = 3
            daemon = false
            tile = true
            "#,
        )
        .expect("parse config");
        assert_eq!(file.port, Some(18080));
        assert_eq!(file.workers, Some(3));
        assert_eq!(file.daemon, Some(false));
        assert_eq!(file.tile, Some(true));
    }

    #[test]
    fn rejects_unknown_fields() {
        let result = toml::from_str::<FileConfig>("unknown_option = 1");
        assert!(result.is_err());
    }

    #[test]
    fn loads_explicit_file() {
        let path =
            std::env::temp_dir().join(format!("qr-gate-config-test-{}.toml", std::process::id()));
        std::fs::write(
            &path,
            r#"
            port = 19999
            workers = 2
            daemon = false
            "#,
        )
        .expect("write test config");
        let config = Config::load(Some(&path)).expect("load config");
        let _ = std::fs::remove_file(&path);
        assert_eq!(config.port, 19999);
        assert_eq!(config.workers, 2);
        assert!(!config.daemon);
    }
}
