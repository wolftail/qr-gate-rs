use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, Context, Result};
use ncnnrs::{Mat as NcnnMat, MatPixelType, Net as NcnnNet, Option as NcnnOption};
use opencv::core::{Mat, ToInputArray};
use opencv::imgproc;
use opencv::prelude::*;

use crate::detector::{clip, deduplicate, BoxRect};

pub struct NcnnDetector {
    net: Arc<NcnnNet>,
}

// Embedded at compile time: the release binary no longer needs models/ on disk.
const DETECT_PARAM: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/wechat_qrcode/detect.param"
));
const DETECT_BIN: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/wechat_qrcode/detect.bin"
));

// NCNN Net is thread-safe: workers share one loaded net and create a
// short-lived Extractor per request.  This keeps one copy of the weights and
// scales much better than one Net per worker.
static SHARED_NET: OnceLock<std::result::Result<Arc<NcnnNet>, String>> = OnceLock::new();

fn load_shared(threads: i32) -> Result<Arc<NcnnNet>> {
    let shared = SHARED_NET.get_or_init(|| {
        let mut opt = NcnnOption::new();
        opt.set_num_threads(threads.max(1) as u32);
        let mut net = NcnnNet::new();
        net.set_option(&opt);
        net.load_param_memory(DETECT_PARAM)
            .map_err(|error| format!("load embedded NCNN param: {error:#}"))?;
        let consumed = net
            .load_model_memory(DETECT_BIN)
            .map_err(|error| format!("load embedded NCNN model: {error:#}"))?;
        if consumed != DETECT_BIN.len() {
            return Err(format!(
                "embedded NCNN model size mismatch: consumed {consumed} of {} bytes",
                DETECT_BIN.len()
            ));
        }
        Ok(Arc::new(net))
    });
    match shared {
        Ok(net) => Ok(net.clone()),
        Err(message) => Err(anyhow!("{message}")),
    }
}

impl NcnnDetector {
    pub fn new(threads: i32) -> Result<Self> {
        Ok(Self {
            net: load_shared(threads).context("load embedded NCNN model")?,
        })
    }

    pub fn forward(
        &self,
        gray: &(impl MatTraitConst + ToInputArray),
        detect_w: i32,
        detect_h: i32,
        orig_w: i32,
        orig_h: i32,
        threshold: f32,
    ) -> Result<Vec<BoxRect>> {
        if detect_w == gray.cols() && detect_h == gray.rows() {
            self.forward_mat(gray, detect_w, detect_h, orig_w, orig_h, threshold)
        } else {
            let mut resized = Mat::default();
            imgproc::resize(
                gray,
                &mut resized,
                opencv::core::Size::new(detect_w, detect_h),
                0.0,
                0.0,
                imgproc::INTER_CUBIC,
            )?;
            self.forward_mat(&resized, detect_w, detect_h, orig_w, orig_h, threshold)
        }
    }

    fn forward_mat(
        &self,
        gray: &impl MatTraitConst,
        detect_w: i32,
        detect_h: i32,
        orig_w: i32,
        orig_h: i32,
        threshold: f32,
    ) -> Result<Vec<BoxRect>> {
        // NCNN's from_pixels is much cheaper than a scalar Rust loop and
        // handles the u8 -> f32 conversion in optimized C++.
        let owned = if gray.is_continuous() {
            None
        } else {
            Some(gray.try_clone()?)
        };
        let ptr = owned.as_ref().map_or_else(|| gray.data(), |mat| mat.data());
        let raw = unsafe { std::slice::from_raw_parts(ptr, (detect_w * detect_h) as usize) };
        let mut input = NcnnMat::from_pixels(raw, MatPixelType::GRAY, detect_w, detect_h, None)?;
        input.substract_mean_normalize(&[0.0], &[1.0 / 255.0]);

        let mut extractor = self.net.create_extractor();
        extractor.input("data", &input)?;
        let mut output = NcnnMat::new();
        extractor.extract("detection_output", &mut output)?;

        // NCNN DetectionOutput output is dims=2, w=6, h=N:
        // [label, score, x0, y0, x1, y1] per detection, coordinates normalised.
        let rows = output.h().max(0) as usize;
        let cols = output.w().max(0) as usize;
        if rows == 0 || cols < 6 {
            return Ok(Vec::new());
        }
        let values =
            unsafe { std::slice::from_raw_parts(output.data() as *const f32, rows * cols) };
        let mut boxes = Vec::new();
        for index in 0..rows {
            let base = index * cols;
            if values[base] != 1.0 {
                continue;
            }
            let score = values[base + 1];
            if score < threshold {
                continue;
            }
            let x0 = clip(values[base + 2] * orig_w as f32, 0.0, orig_w as f32 - 1.0);
            let y0 = clip(values[base + 3] * orig_h as f32, 0.0, orig_h as f32 - 1.0);
            let x1 = clip(values[base + 4] * orig_w as f32, 0.0, orig_w as f32 - 1.0);
            let y1 = clip(values[base + 5] * orig_h as f32, 0.0, orig_h as f32 - 1.0);
            if x1 - x0 < 4.0 || y1 - y0 < 4.0 {
                continue;
            }
            boxes.push(BoxRect {
                x0,
                y0,
                x1,
                y1,
                score,
            });
        }
        boxes.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(deduplicate(boxes))
    }
}
