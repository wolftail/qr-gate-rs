use std::fmt;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use opencv::core::{Mat, Scalar, Size, ToInputArray, CV_32F};
use opencv::dnn;
use opencv::imgcodecs;
use opencv::imgproc;
use opencv::prelude::*;

#[cfg(feature = "ncnn")]
use crate::ncnn_backend::NcnnDetector;

const MAX_DECODED_PIXELS: u64 = 2_000_000;
const MIN_DECODED_SIDE: u64 = 300;
const MIN_DECODED_PIXELS: u64 = 120_000;
const MIN_DETECT_SIDE: i32 = 32;
const MAX_IMAGE_PIXELS: u64 = 64_000_000;
// OpenCV enum value; kept numeric so builds against OpenCV headers that
// predate the named constant still compile.
#[cfg(not(feature = "ncnn"))]
const DNN_TARGET_CPU_FP16: i32 = 10;

#[derive(Debug)]
pub struct InvalidImage(pub String);

impl fmt::Display for InvalidImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidImage {}

#[derive(Debug, Clone)]
pub struct BoxRect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct Detection {
    pub has_qr: bool,
    pub count: usize,
    pub score: f32,
    pub boxes: Vec<BoxRect>,
    pub width: i32,
    pub height: i32,
    pub contents: Vec<String>,
    pub infer_ms: f64,
}

enum Backend {
    #[allow(dead_code)]
    OpenCv(dnn::Net),
    #[cfg(feature = "ncnn")]
    Ncnn(NcnnDetector),
}

pub struct Detector {
    backend: Backend,
    threshold: f32,
    target_area: f64,
}

impl Detector {
    pub fn new(
        model_dir: &Path,
        threshold: f32,
        target_area: i32,
        opencv_threads: i32,
        dnn_fp16: bool,
        ncnn_threads: i32,
    ) -> Result<Self> {
        let prototxt = model_dir.join("detect.prototxt");
        let caffemodel = model_dir.join("detect.caffemodel");
        for path in [&prototxt, &caffemodel] {
            if !path.is_file() {
                return Err(anyhow!(
                    "missing WeChat QR model file: {} (run scripts/download_models.sh)",
                    path.display()
                ));
            }
        }

        // One request is already parallelised by the worker pool.  Letting
        // OpenCV spawn its own threads on top of that causes oversubscription.
        // 0 keeps OpenCV's default (useful only with a single worker).
        if opencv_threads > 0 {
            opencv::core::set_num_threads(opencv_threads)
                .context("configure OpenCV thread count")?;
        }
        opencv::core::set_use_optimized(true)?;

        #[cfg(feature = "ncnn")]
        let backend = {
            let _ = (dnn_fp16, prototxt, caffemodel);
            Backend::Ncnn(NcnnDetector::new(model_dir, ncnn_threads)?)
        };

        #[cfg(not(feature = "ncnn"))]
        let backend = {
            let _ = ncnn_threads;
            let mut net = dnn::read_net_from_caffe(
                prototxt.to_string_lossy().as_ref(),
                caffemodel.to_string_lossy().as_ref(),
            )
            .context("load WeChat detector Caffe model")?;
            net.set_preferable_backend(dnn::DNN_BACKEND_OPENCV)?;
            // FP16 is only supported by the ARM backend.  x86 / Rosetta builds
            // stay on FP32; if the ARM build rejects the target, fall back too.
            let want_fp16 = dnn_fp16 && cfg!(target_arch = "aarch64");
            if want_fp16 {
                if let Err(error) = net.set_preferable_target(DNN_TARGET_CPU_FP16) {
                    tracing::warn!(%error, "CPU_FP16 target unavailable, falling back to CPU");
                    net.set_preferable_target(dnn::DNN_TARGET_CPU)?;
                }
            } else {
                net.set_preferable_target(dnn::DNN_TARGET_CPU)?;
            }
            Backend::OpenCv(net)
        };

        let mut detector = Self {
            backend,
            threshold,
            target_area: f64::from(target_area),
        };
        detector.warmup()?;
        Ok(detector)
    }

    fn warmup(&mut self) -> Result<()> {
        let gray =
            Mat::new_rows_cols_with_default(384, 384, opencv::core::CV_8UC1, Scalar::all(255.0))?;
        self.detect_gray(&gray, self.threshold)?;
        Ok(())
    }

    pub fn detect_bytes(
        &mut self,
        data: &[u8],
        tile: bool,
        threshold: Option<f32>,
    ) -> Result<Detection> {
        self.analyze(data, tile, threshold, false)
    }

    pub fn decode_bytes(
        &mut self,
        data: &[u8],
        tile: bool,
        threshold: Option<f32>,
    ) -> Result<Detection> {
        self.analyze(data, tile, threshold, true)
    }

    fn analyze(
        &mut self,
        data: &[u8],
        tile: bool,
        threshold: Option<f32>,
        decode_contents: bool,
    ) -> Result<Detection> {
        let started = Instant::now();
        let gray = self.decode(data)?;
        let threshold = threshold.unwrap_or(self.threshold);

        let mut boxes = self.detect_gray(&gray, threshold)?;
        if tile && boxes.is_empty() {
            boxes = self.detect_tiles(&gray, threshold)?;
        }
        let contents = if decode_contents && !boxes.is_empty() {
            self.decode_boxes(&gray, &boxes)?
        } else {
            Vec::new()
        };

        let height = gray.rows();
        let width = gray.cols();
        let score = boxes.first().map_or(0.0, |b| b.score);
        Ok(Detection {
            has_qr: !boxes.is_empty(),
            count: boxes.len(),
            score,
            boxes,
            width,
            height,
            contents,
            infer_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn decode_boxes(&self, gray: &Mat, boxes: &[BoxRect]) -> Result<Vec<String>> {
        let mut contents = Vec::new();
        let width = gray.cols();
        let height = gray.rows();
        for detected in boxes {
            let padding = ((detected.x1 - detected.x0).max(detected.y1 - detected.y0) * 0.15).ceil()
                as i32
                + 4;
            let x0 = (detected.x0 as i32 - padding).max(0);
            let y0 = (detected.y0 as i32 - padding).max(0);
            let x1 = (detected.x1 as i32 + padding).min(width);
            let y1 = (detected.y1 as i32 + padding).min(height);
            if x1 - x0 < 16 || y1 - y0 < 16 {
                continue;
            }
            let roi = Mat::roi(gray, opencv::core::Rect::new(x0, y0, x1 - x0, y1 - y0))?;
            let crop = roi.try_clone()?;
            if let Some(text) = decode_crop(&crop)? {
                if !text.is_empty() && !contents.contains(&text) {
                    contents.push(text);
                }
            }
        }
        Ok(contents)
    }

    fn decode(&self, data: &[u8]) -> Result<Mat> {
        if data.is_empty() {
            return Err(InvalidImage("empty image body".to_string()).into());
        }
        let mut buffer = Mat::new_rows_cols_with_default(
            1,
            data.len() as i32,
            opencv::core::CV_8UC1,
            Scalar::all(0.0),
        )?;
        unsafe {
            std::slice::from_raw_parts_mut(buffer.data_mut(), data.len()).copy_from_slice(data);
        }
        let dimensions = image_dimensions(data)?;
        let reduction = dimensions.map_or(2, |(w, h)| choose_reduction(w, h));

        let flag = match reduction {
            1 => imgcodecs::IMREAD_GRAYSCALE,
            2 => imgcodecs::IMREAD_REDUCED_GRAYSCALE_2,
            4 => imgcodecs::IMREAD_REDUCED_GRAYSCALE_4,
            _ => imgcodecs::IMREAD_REDUCED_GRAYSCALE_8,
        };
        let mut image = decode_image(&buffer, flag)?;
        if image.empty() && reduction != 1 {
            image = decode_image(&buffer, imgcodecs::IMREAD_GRAYSCALE)?;
        }
        if image.empty() {
            return Err(InvalidImage("unsupported or corrupt image".to_string()).into());
        }

        if reduction != 1
            && (i64::from(image.cols()) * i64::from(image.rows())) < MIN_DECODED_PIXELS as i64
        {
            let full = decode_image(&buffer, imgcodecs::IMREAD_GRAYSCALE)?;
            if !full.empty() && full.total() >= image.total() {
                image = full;
            }
        }
        Ok(image)
    }

    fn detect_gray(
        &mut self,
        gray: &(impl MatTraitConst + ToInputArray),
        threshold: f32,
    ) -> Result<Vec<BoxRect>> {
        let width = gray.cols();
        let height = gray.rows();
        if width < MIN_DETECT_SIDE || height < MIN_DETECT_SIDE {
            return Ok(Vec::new());
        }

        let scale = (self.target_area / (f64::from(width) * f64::from(height)))
            .sqrt()
            .min(1.0);
        let detect_w = ((f64::from(width) * scale).round() as i32).max(8);
        let detect_h = ((f64::from(height) * scale).round() as i32).max(8);

        let boxes = match &mut self.backend {
            Backend::OpenCv(net) => {
                detect_open_cv(net, gray, detect_w, detect_h, width, height, threshold)?
            }
            #[cfg(feature = "ncnn")]
            Backend::Ncnn(ncnn) => {
                ncnn.forward(gray, detect_w, detect_h, width, height, threshold)?
            }
        };
        Ok(boxes)
    }

    fn detect_tiles(&mut self, gray: &Mat, threshold: f32) -> Result<Vec<BoxRect>> {
        let width = gray.cols();
        let height = gray.rows();
        if width.min(height) < 600 {
            return Ok(Vec::new());
        }
        let mid_x = width / 2;
        let mid_y = height / 2;
        let pad_x = (width / 20).max(8);
        let pad_y = (height / 20).max(8);
        let regions = [
            (
                0,
                0,
                (mid_x + pad_x).min(width),
                (mid_y + pad_y).min(height),
            ),
            (
                (mid_x - pad_x).max(0),
                0,
                width,
                (mid_y + pad_y).min(height),
            ),
            (
                0,
                (mid_y - pad_y).max(0),
                (mid_x + pad_x).min(width),
                height,
            ),
            (
                (mid_x - pad_x).max(0),
                (mid_y - pad_y).max(0),
                width,
                height,
            ),
        ];

        let mut boxes = Vec::new();
        for (x0, y0, x1, y1) in regions {
            let roi = Mat::roi(gray, opencv::core::Rect::new(x0, y0, x1 - x0, y1 - y0))?;
            for mut b in self.detect_gray(&roi, threshold)? {
                b.x0 += x0 as f32;
                b.y0 += y0 as f32;
                b.x1 += x0 as f32;
                b.y1 += y0 as f32;
                boxes.push(b);
            }
        }
        Ok(deduplicate(boxes))
    }
}

fn decode_crop(crop: &Mat) -> Result<Option<String>> {
    let width = crop.cols().max(0) as usize;
    let height = crop.rows().max(0) as usize;
    if width == 0 || height == 0 {
        return Ok(None);
    }
    let bytes = unsafe { std::slice::from_raw_parts(crop.data(), width * height) };
    let mut decoder = quircs::Quirc::default();
    let codes = decoder.identify(width, height, bytes);
    for code in codes {
        let Ok(code) = code else { continue };
        let Ok(decoded) = code.decode() else { continue };
        let text = String::from_utf8_lossy(&decoded.payload).to_string();
        if !text.is_empty() {
            return Ok(Some(text));
        }
    }
    Ok(None)
}

fn decode_image(buffer: &Mat, flag: i32) -> Result<Mat, InvalidImage> {
    imgcodecs::imdecode(buffer, flag)
        .map_err(|error| InvalidImage(format!("unsupported or corrupt image: {error}")))
}

#[allow(dead_code)]
fn detect_open_cv(
    net: &mut dnn::Net,
    gray: &(impl MatTraitConst + ToInputArray),
    detect_w: i32,
    detect_h: i32,
    width: i32,
    height: i32,
    threshold: f32,
) -> Result<Vec<BoxRect>> {
    let blob = if detect_w != width || detect_h != height {
        let mut resized = Mat::default();
        imgproc::resize(
            gray,
            &mut resized,
            Size::new(detect_w, detect_h),
            0.0,
            0.0,
            imgproc::INTER_CUBIC,
        )?;
        dnn::blob_from_image(
            &resized,
            1.0 / 255.0,
            Size::new(detect_w, detect_h),
            Scalar::all(0.0),
            false,
            false,
            CV_32F,
        )?
    } else {
        dnn::blob_from_image(
            gray,
            1.0 / 255.0,
            Size::new(detect_w, detect_h),
            Scalar::all(0.0),
            false,
            false,
            CV_32F,
        )?
    };

    net.set_input(&blob, "data", 1.0, Scalar::all(0.0))?;
    let probabilities = net.forward_single("detection_output")?;
    let rows = probabilities.reshape(1, 100)?;

    let mut boxes = Vec::new();
    for row in 0..rows.rows() {
        let label = *rows.at_2d::<f32>(row, 1)?;
        if label != 1.0 {
            continue;
        }
        let score = *rows.at_2d::<f32>(row, 2)?;
        if score < threshold {
            continue;
        }
        let x0 = clip(
            *rows.at_2d::<f32>(row, 3)? * width as f32,
            0.0,
            width as f32 - 1.0,
        );
        let y0 = clip(
            *rows.at_2d::<f32>(row, 4)? * height as f32,
            0.0,
            height as f32 - 1.0,
        );
        let x1 = clip(
            *rows.at_2d::<f32>(row, 5)? * width as f32,
            0.0,
            width as f32 - 1.0,
        );
        let y1 = clip(
            *rows.at_2d::<f32>(row, 6)? * height as f32,
            0.0,
            height as f32 - 1.0,
        );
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

fn image_dimensions(data: &[u8]) -> Result<Option<(u64, u64)>, InvalidImage> {
    let size = match imagesize::blob_size(data) {
        Ok(size) => size,
        Err(_) => return Ok(None),
    };
    let width = size.width as u64;
    let height = size.height as u64;
    if width == 0 || height == 0 {
        return Ok(None);
    }
    if width * height > MAX_IMAGE_PIXELS {
        return Err(InvalidImage(format!(
            "image has {} pixels; limit is {}",
            width * height,
            MAX_IMAGE_PIXELS
        )));
    }
    Ok(Some((width, height)))
}

fn choose_reduction(width: u64, height: u64) -> u64 {
    if width * height <= MAX_DECODED_PIXELS {
        return 1;
    }
    let mut reduction = 1;
    for candidate in [2, 4, 8] {
        if width.min(height) / candidate < MIN_DECODED_SIDE {
            break;
        }
        reduction = candidate;
        if (width * height) / (candidate * candidate) <= MAX_DECODED_PIXELS {
            break;
        }
    }
    reduction
}

pub(crate) fn clip(value: f32, lo: f32, hi: f32) -> f32 {
    value.max(lo).min(hi)
}

fn iou(a: &BoxRect, b: &BoxRect) -> f32 {
    let ix0 = a.x0.max(b.x0);
    let iy0 = a.y0.max(b.y0);
    let ix1 = a.x1.min(b.x1);
    let iy1 = a.y1.min(b.y1);
    let intersection = (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0);
    if intersection <= 0.0 {
        return 0.0;
    }
    let area_a = (a.x1 - a.x0) * (a.y1 - a.y0);
    let area_b = (b.x1 - b.x0) * (b.y1 - b.y0);
    let union = area_a + area_b - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}

pub(crate) fn deduplicate(boxes: Vec<BoxRect>) -> Vec<BoxRect> {
    let mut kept: Vec<BoxRect> = Vec::new();
    for candidate in boxes {
        if kept.iter().all(|other| iou(&candidate, other) < 0.45) {
            kept.push(candidate);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn detector() -> Detector {
        Detector::new(Path::new("models/wechat_qrcode"), 0.5, 160_000, 1, true, 1)
            .expect("load detector")
    }

    #[test]
    fn detects_known_qr() {
        let data = std::fs::read("tests/data/qr2.jpg").expect("sample image");
        let result = detector().detect_bytes(&data, false, None).expect("detect");
        assert!(result.has_qr);
        assert!(result.score > 0.8);
        assert_eq!(result.count, 1);
    }

    #[test]
    fn blank_image_is_a_miss() {
        let data = std::fs::read("tests/data/blank.png").expect("blank image");
        let result = detector().detect_bytes(&data, false, None).expect("detect");
        assert!(!result.has_qr);
        assert_eq!(result.count, 0);
    }

    #[test]
    fn decodes_real_qr_content() {
        let data = std::fs::read("tests/data/real_qr.png").expect("real qr image");
        let result = detector().decode_bytes(&data, false, None).expect("decode");
        assert!(result.has_qr);
        assert!(
            result
                .contents
                .iter()
                .any(|content| content == "https://example.com/hello"),
            "contents: {:?}",
            result.contents
        );
    }

    #[test]
    fn threshold_can_suppress_detection() {
        let data = std::fs::read("tests/data/qr2.jpg").expect("sample image");
        let result = detector()
            .detect_bytes(&data, false, Some(0.99))
            .expect("detect");
        assert!(!result.has_qr);
    }

    #[test]
    fn invalid_image_is_reported() {
        let error = detector()
            .detect_bytes(b"not an image", false, None)
            .expect_err("must fail");
        assert!(error.downcast_ref::<InvalidImage>().is_some());
    }

    #[test]
    fn reduction_policy() {
        assert_eq!(choose_reduction(1125, 1497), 1);
        assert_eq!(choose_reduction(4000, 3000), 4);
        assert_eq!(choose_reduction(8000, 6000), 8);
        assert_eq!(choose_reduction(12000, 1000), 2);
    }
}
