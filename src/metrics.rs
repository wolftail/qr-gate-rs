use std::fmt::Write;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

const LATENCY_BUCKETS_MS: [u64; 10] = [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000];

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests_total: AtomicU64,
    pub hits_total: AtomicU64,
    pub misses_total: AtomicU64,
    pub invalid_total: AtomicU64,
    pub rejected_total: AtomicU64,
    pub internal_errors_total: AtomicU64,
    pub inflight: AtomicI64,
    pub max_inflight: AtomicU64,
    pub infer_us_sum: AtomicU64,
    pub infer_count: AtomicU64,
    pub queue_us_sum: AtomicU64,
    pub latency_us_sum: AtomicU64,
    pub latency_count: AtomicU64,
    pub latency_buckets: [AtomicU64; LATENCY_BUCKETS_MS.len()],
}

impl Metrics {
    pub fn observe(&self, hit: bool, infer_ms: f64, queue_ms: f64, latency_ms: f64) {
        let infer_us = millis_to_micros(infer_ms);
        let queue_us = millis_to_micros(queue_ms);
        let latency_us = millis_to_micros(latency_ms);

        self.infer_us_sum.fetch_add(infer_us, Ordering::Relaxed);
        self.infer_count.fetch_add(1, Ordering::Relaxed);
        self.queue_us_sum.fetch_add(queue_us, Ordering::Relaxed);
        self.latency_us_sum.fetch_add(latency_us, Ordering::Relaxed);
        self.latency_count.fetch_add(1, Ordering::Relaxed);

        if hit {
            self.hits_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses_total.fetch_add(1, Ordering::Relaxed);
        }

        // Prometheus histograms are cumulative.
        for (index, upper_bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            if latency_ms <= *upper_bound as f64 {
                self.latency_buckets[index].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn render(&self, workers: usize, queue_capacity: usize) -> String {
        let infer_count = self.infer_count.load(Ordering::Relaxed);
        let latency_count = self.latency_count.load(Ordering::Relaxed);
        let infer_sum = self.infer_us_sum.load(Ordering::Relaxed) as f64 / 1000.0;
        let queue_sum = self.queue_us_sum.load(Ordering::Relaxed) as f64 / 1000.0;
        let latency_sum = self.latency_us_sum.load(Ordering::Relaxed) as f64 / 1000.0;

        let mut out = String::with_capacity(2048);
        let _ = writeln!(
            out,
            "# HELP qr_gate_requests_total HTTP detection requests received."
        );
        let _ = writeln!(out, "# TYPE qr_gate_requests_total counter");
        let _ = writeln!(
            out,
            "qr_gate_requests_total {}",
            self.requests_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_hits_total Requests for which a QR code was detected."
        );
        let _ = writeln!(out, "# TYPE qr_gate_hits_total counter");
        let _ = writeln!(
            out,
            "qr_gate_hits_total {}",
            self.hits_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_misses_total Requests for which no QR code was detected."
        );
        let _ = writeln!(out, "# TYPE qr_gate_misses_total counter");
        let _ = writeln!(
            out,
            "qr_gate_misses_total {}",
            self.misses_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_invalid_total Requests rejected because the image was invalid."
        );
        let _ = writeln!(out, "# TYPE qr_gate_invalid_total counter");
        let _ = writeln!(
            out,
            "qr_gate_invalid_total {}",
            self.invalid_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_rejected_total Requests rejected because a bounded queue was full."
        );
        let _ = writeln!(out, "# TYPE qr_gate_rejected_total counter");
        let _ = writeln!(
            out,
            "qr_gate_rejected_total {}",
            self.rejected_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_internal_errors_total Unexpected server errors."
        );
        let _ = writeln!(out, "# TYPE qr_gate_internal_errors_total counter");
        let _ = writeln!(
            out,
            "qr_gate_internal_errors_total {}",
            self.internal_errors_total.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_inflight Requests currently queued or in inference."
        );
        let _ = writeln!(out, "# TYPE qr_gate_inflight gauge");
        let _ = writeln!(
            out,
            "qr_gate_inflight {}",
            self.inflight.load(Ordering::Relaxed)
        );
        let _ = writeln!(
            out,
            "# HELP qr_gate_max_inflight Peak simultaneous requests."
        );
        let _ = writeln!(out, "# TYPE qr_gate_max_inflight gauge");
        let _ = writeln!(
            out,
            "qr_gate_max_inflight {}",
            self.max_inflight.load(Ordering::Relaxed)
        );
        let _ = writeln!(out, "# HELP qr_gate_workers Detector worker threads.");
        let _ = writeln!(out, "# TYPE qr_gate_workers gauge");
        let _ = writeln!(out, "qr_gate_workers {workers}");
        let _ = writeln!(
            out,
            "# HELP qr_gate_queue_capacity Additional requests allowed to wait."
        );
        let _ = writeln!(out, "# TYPE qr_gate_queue_capacity gauge");
        let _ = writeln!(out, "qr_gate_queue_capacity {queue_capacity}");
        let _ = writeln!(
            out,
            "# HELP qr_gate_infer_ms Inference latency (decode + CNN)."
        );
        let _ = writeln!(out, "# TYPE qr_gate_infer_ms summary");
        let _ = writeln!(out, "qr_gate_infer_ms_sum {infer_sum:.3}");
        let _ = writeln!(out, "qr_gate_infer_ms_count {infer_count}");
        let _ = writeln!(
            out,
            "# HELP qr_gate_queue_wait_ms Time spent waiting for a worker."
        );
        let _ = writeln!(out, "# TYPE qr_gate_queue_wait_ms summary");
        let _ = writeln!(out, "qr_gate_queue_wait_ms_sum {queue_sum:.3}");
        let _ = writeln!(out, "# HELP qr_gate_latency_ms End-to-end request latency.");
        let _ = writeln!(out, "# TYPE qr_gate_latency_ms histogram");
        for (upper_bound, bucket) in LATENCY_BUCKETS_MS.iter().zip(self.latency_buckets.iter()) {
            let _ = writeln!(
                out,
                "qr_gate_latency_ms_bucket{{le=\"{upper_bound}\"}} {}",
                bucket.load(Ordering::Relaxed)
            );
        }
        let _ = writeln!(
            out,
            "qr_gate_latency_ms_bucket{{le=\"+Inf\"}} {latency_count}"
        );
        let _ = writeln!(out, "qr_gate_latency_ms_sum {latency_sum:.3}");
        let _ = writeln!(out, "qr_gate_latency_ms_count {latency_count}");
        out
    }
}

fn millis_to_micros(value: f64) -> u64 {
    (value * 1000.0).round().max(0.0) as u64
}
