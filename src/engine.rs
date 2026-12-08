use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use async_channel::{bounded, Receiver, Sender};
use tokio::sync::oneshot;
use tokio::time::timeout;

use crate::config::Config;
use crate::detector::{Detection, Detector, InvalidImage};
use crate::metrics::Metrics;

struct Job {
    data: Vec<u8>,
    tile: bool,
    threshold: Option<f32>,
    decode: bool,
    reply: oneshot::Sender<std::result::Result<Detection, WorkerError>>,
}

#[derive(Debug, Clone)]
pub enum WorkerError {
    Invalid(String),
    Internal(String),
}

#[derive(Debug)]
pub enum EngineError {
    Overloaded,
    Closed,
    Invalid(String),
    Internal(String),
}

pub struct Engine {
    sender: Sender<Job>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    metrics: Arc<Metrics>,
    queue_timeout: Duration,
}

impl Engine {
    pub fn start(config: &Config, metrics: Arc<Metrics>) -> Result<Self> {
        let (ready_tx, ready_rx) = mpsc::channel::<std::result::Result<(), String>>();
        // Capacity 0 is a rendezvous channel in async-channel; keeping at
        // least one slot is friendlier to bursty traffic and matches the
        // documented "extra queued requests" semantics.
        let (sender, receiver) = bounded::<Job>(config.queue_size.max(1));
        let mut handles = Vec::with_capacity(config.workers);

        for index in 0..config.workers {
            let receiver = receiver.clone();
            let ready = ready_tx.clone();
            let model_dir = config.model_dir.clone();
            let threshold = config.threshold;
            let target_area = config.target_area;
            let opencv_threads = config.opencv_threads;
            let dnn_fp16 = config.dnn_fp16;
            let ncnn_threads = config.ncnn_threads;
            let handle = thread::Builder::new()
                .name(format!("qr-detect-{index}"))
                .spawn(move || {
                    worker_loop(
                        receiver,
                        ready,
                        &model_dir,
                        threshold,
                        target_area,
                        opencv_threads,
                        dnn_fp16,
                        ncnn_threads,
                    )
                })
                .context("spawn detector worker")?;
            handles.push(handle);
        }
        drop(ready_tx);
        drop(receiver);

        for _ in 0..config.workers {
            match ready_rx.recv_timeout(Duration::from_secs(60)) {
                Ok(Ok(())) => {}
                Ok(Err(message)) => {
                    drop(sender);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    bail!("detector worker failed to initialise: {message}");
                }
                Err(error) => {
                    drop(sender);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    bail!("detector workers did not start: {error}");
                }
            }
        }

        tracing::info!(
            workers = config.workers,
            queue = config.queue_size,
            models = %config.model_dir.display(),
            "detector pool ready (CNN resident in memory)"
        );

        Ok(Self {
            sender,
            handles: Mutex::new(handles),
            metrics,
            queue_timeout: config.queue_timeout,
        })
    }

    pub async fn detect(
        &self,
        data: Vec<u8>,
        tile: bool,
        threshold: Option<f32>,
        decode: bool,
    ) -> std::result::Result<(Detection, f64), EngineError> {
        let started = Instant::now();
        let (reply, response) = oneshot::channel();
        let job = Job {
            data,
            tile,
            threshold,
            decode,
            reply,
        };

        match timeout(self.queue_timeout, self.sender.send(job)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => return Err(EngineError::Closed),
            Err(_) => {
                self.metrics.rejected_total.fetch_add(1, Ordering::Relaxed);
                return Err(EngineError::Overloaded);
            }
        }
        let queue_ms = started.elapsed().as_secs_f64() * 1000.0;

        let inflight = self.metrics.inflight.fetch_add(1, Ordering::Relaxed) + 1;
        self.metrics
            .max_inflight
            .fetch_max(inflight.max(0) as u64, Ordering::Relaxed);
        // The guard also runs if the client disconnects while the worker is
        // still computing, so the in-flight gauge cannot leak.
        let _inflight_guard = InflightGuard {
            metrics: self.metrics.clone(),
        };
        let outcome = response.await;

        let detection = match outcome {
            Ok(Ok(detection)) => detection,
            Ok(Err(WorkerError::Invalid(message))) => return Err(EngineError::Invalid(message)),
            Ok(Err(WorkerError::Internal(message))) => return Err(EngineError::Internal(message)),
            Err(_) => return Err(EngineError::Closed),
        };

        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.metrics
            .observe(detection.has_qr, detection.infer_ms, queue_ms, latency_ms);
        Ok((detection, queue_ms))
    }

    pub fn shutdown(&self) {
        self.sender.close();
        let mut handles = match self.handles.lock() {
            Ok(handles) => handles,
            Err(poisoned) => poisoned.into_inner(),
        };
        for handle in handles.drain(..) {
            let _ = handle.join();
        }
    }
}

struct InflightGuard {
    metrics: Arc<Metrics>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.metrics.inflight.fetch_sub(1, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    receiver: Receiver<Job>,
    ready: mpsc::Sender<std::result::Result<(), String>>,
    model_dir: &std::path::Path,
    threshold: f32,
    target_area: i32,
    opencv_threads: i32,
    dnn_fp16: bool,
    ncnn_threads: i32,
) {
    let mut detector = match Detector::new(
        model_dir,
        threshold,
        target_area,
        opencv_threads,
        dnn_fp16,
        ncnn_threads,
    ) {
        Ok(detector) => {
            let _ = ready.send(Ok(()));
            detector
        }
        Err(error) => {
            let _ = ready.send(Err(format!("{error:#}")));
            return;
        }
    };

    while let Ok(job) = receiver.recv_blocking() {
        let result = catch_unwind(AssertUnwindSafe(|| {
            if job.decode {
                detector.decode_bytes(&job.data, job.tile, job.threshold)
            } else {
                detector.detect_bytes(&job.data, job.tile, job.threshold)
            }
        }));
        let mapped = match result {
            Ok(Ok(detection)) => Ok(detection),
            Ok(Err(error)) => Err(classify(error)),
            Err(_) => Err(WorkerError::Internal("detector panicked".to_string())),
        };
        let _ = job.reply.send(mapped);
    }
}

fn classify(error: anyhow::Error) -> WorkerError {
    if error.downcast_ref::<InvalidImage>().is_some() {
        WorkerError::Invalid(error.to_string())
    } else {
        WorkerError::Internal(format!("{error:#}"))
    }
}
