use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Semaphore;
use tokio::time::timeout;

use crate::config::Config;
use crate::engine::{Engine, EngineError};
use crate::metrics::Metrics;

#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Engine>,
    pub config: Arc<Config>,
    pub metrics: Arc<Metrics>,
    pub body_gate: Arc<Semaphore>,
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/v1/detect", post(detect))
        .route("/detect", post(detect))
        .route("/v1/decode", post(decode))
        .route("/decode", post(decode))
        .route("/healthz", get(health))
        .route("/readyz", get(health))
        .route("/metrics", get(metrics))
        .with_state(state)
}

#[derive(Debug, Deserialize, Default)]
struct DetectQuery {
    tile: Option<String>,
    threshold: Option<String>,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    workers: usize,
    queue_capacity: usize,
    inflight: i64,
}

async fn detect(
    State(state): State<AppState>,
    Query(query): Query<DetectQuery>,
    request: Request,
) -> Result<Response, AppError> {
    handle_detection(state, query, request, false).await
}

async fn decode(
    State(state): State<AppState>,
    Query(query): Query<DetectQuery>,
    request: Request,
) -> Result<Response, AppError> {
    handle_detection(state, query, request, true).await
}

async fn handle_detection(
    state: AppState,
    query: DetectQuery,
    request: Request,
    decode_contents: bool,
) -> Result<Response, AppError> {
    state.metrics.requests_total.fetch_add(1, Ordering::Relaxed);

    let content_type = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    if let Some(value) = request.headers().get(header::CONTENT_LENGTH) {
        match value
            .to_str()
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
        {
            Some(length) if length > state.config.max_body_bytes => {
                return Err(AppError::payload_too_large());
            }
            None => return Err(AppError::bad_request("invalid Content-Length")),
            _ => {}
        }
    }

    let tile = parse_tile(query.tile.as_deref(), state.config.tile_default)?;
    let threshold = parse_threshold(query.threshold.as_deref(), state.config.threshold)?;

    // Bound buffered bodies independently from inference.  Slow uploads must
    // not be able to pin all worker slots or exhaust memory.
    let permit = match timeout(
        state.config.queue_timeout,
        state.body_gate.clone().acquire_owned(),
    )
    .await
    {
        Ok(Ok(permit)) => permit,
        Ok(Err(_)) => return Err(AppError::unavailable()),
        Err(_) => {
            state.metrics.rejected_total.fetch_add(1, Ordering::Relaxed);
            return Err(AppError::overloaded());
        }
    };

    let raw = match timeout(
        state.config.body_timeout,
        read_body(request.into_body(), state.config.max_body_bytes),
    )
    .await
    {
        Ok(result) => result?,
        Err(_) => return Err(AppError::body_timeout()),
    };
    let image = extract_image(&content_type, raw).await?;
    drop(permit);

    let (detection, queue_ms) = match state
        .engine
        .detect(image, tile, Some(threshold), decode_contents)
        .await
    {
        Ok(result) => result,
        Err(error) => {
            match &error {
                EngineError::Invalid(_) => {
                    state.metrics.invalid_total.fetch_add(1, Ordering::Relaxed);
                }
                EngineError::Internal(_) => {
                    state
                        .metrics
                        .internal_errors_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                EngineError::Overloaded | EngineError::Closed => {}
            }
            return Err(error.into());
        }
    };

    let boxes: Vec<[f64; 4]> = detection
        .boxes
        .iter()
        .map(|box_rect| {
            [
                round_to(box_rect.x0, 1),
                round_to(box_rect.y0, 1),
                round_to(box_rect.x1, 1),
                round_to(box_rect.y1, 1),
            ]
        })
        .collect();
    let mut payload = json!({
        "has_qr": detection.has_qr,
        "count": detection.count,
        "score": round_to(detection.score, 4),
        "boxes": boxes,
        "width": detection.width,
        "height": detection.height,
        "infer_ms": round_to64(detection.infer_ms, 2),
    });
    let decoded_count = detection.contents.len();
    if decode_contents {
        payload["contents"] = json!(detection.contents);
        payload["decoded_count"] = json!(decoded_count);
    }

    let mut response = (StatusCode::OK, Json(payload)).into_response();
    insert_header(
        &mut response,
        "x-infer-ms",
        format!("{:.2}", detection.infer_ms),
    );
    insert_header(&mut response, "x-queue-ms", format!("{queue_ms:.2}"));
    if decode_contents {
        insert_header(&mut response, "x-decoded-count", decoded_count.to_string());
    }
    insert_header(&mut response, "cache-control", "no-store".to_string());
    Ok(response)
}

async fn health(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        workers: state.config.workers,
        queue_capacity: state.config.queue_size,
        inflight: state.metrics.inflight.load(Ordering::Relaxed).max(0),
    })
}

async fn metrics(State(state): State<AppState>) -> Response {
    let body = state
        .metrics
        .render(state.config.workers, state.config.queue_size);
    Response::builder()
        .status(StatusCode::OK)
        .header(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )
        .body(Body::from(body))
        .expect("static metrics response")
}

async fn read_body(body: Body, max_bytes: usize) -> Result<Vec<u8>, AppError> {
    let mut stream = body.into_data_stream();
    let mut buffer = Vec::with_capacity(64 * 1024);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| AppError::bad_request("failed to read request body"))?;
        if buffer.len() + chunk.len() > max_bytes {
            return Err(AppError::payload_too_large());
        }
        buffer.extend_from_slice(&chunk);
    }
    Ok(buffer)
}

async fn extract_image(content_type: &str, raw: Vec<u8>) -> Result<Vec<u8>, AppError> {
    let is_multipart = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("multipart/form-data");
    if !is_multipart {
        return Ok(raw);
    }
    if raw.is_empty() {
        return Err(AppError::bad_request("empty multipart body"));
    }

    let boundary =
        multer::parse_boundary(content_type).map_err(|_| AppError::invalid_multipart())?;
    let stream =
        futures_util::stream::once(async move { Ok::<Bytes, std::io::Error>(Bytes::from(raw)) });
    let mut multipart = multer::Multipart::new(stream, boundary);

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|_| AppError::invalid_multipart())?
    {
        let name = field.name().unwrap_or("").to_string();
        if name == "image" || name == "file" {
            return field
                .bytes()
                .await
                .map(|bytes| bytes.to_vec())
                .map_err(|_| AppError::invalid_multipart());
        }
    }
    Err(AppError::missing_image())
}

fn parse_tile(value: Option<&str>, default: bool) -> Result<bool, AppError> {
    match value {
        None | Some("") => Ok(default),
        Some(value) => match value.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            _ => Err(AppError::bad_request("tile must be one of 0/1/true/false")),
        },
    }
}

fn parse_threshold(value: Option<&str>, default: f32) -> Result<f32, AppError> {
    let Some(value) = value else {
        return Ok(default);
    };
    if value.is_empty() {
        return Ok(default);
    }
    let threshold: f32 = value
        .parse()
        .map_err(|_| AppError::bad_request("threshold must be a number"))?;
    if !(0.01..=0.99).contains(&threshold) {
        return Err(AppError::bad_request("threshold must be in [0.01, 0.99]"));
    }
    Ok(threshold)
}

fn insert_header(response: &mut Response, name: &'static str, value: String) {
    if let Ok(value) = HeaderValue::from_str(&value) {
        response.headers_mut().insert(name, value);
    }
}

fn round_to(value: f32, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (f64::from(value) * factor).round() / factor
}

fn round_to64(value: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (value * factor).round() / factor
}

#[derive(Debug)]
struct AppError {
    status: StatusCode,
    code: &'static str,
    message: String,
    retry_after: bool,
}

impl AppError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "bad_request",
            message: message.into(),
            retry_after: false,
        }
    }

    fn invalid_multipart() -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "invalid_multipart",
            message: "malformed multipart body".to_string(),
            retry_after: false,
        }
    }

    fn missing_image() -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "missing_image",
            message: "multipart form must contain a file field named 'image'".to_string(),
            retry_after: false,
        }
    }

    fn payload_too_large() -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            code: "payload_too_large",
            message: "image body exceeds the configured limit".to_string(),
            retry_after: false,
        }
    }

    fn body_timeout() -> Self {
        Self {
            status: StatusCode::REQUEST_TIMEOUT,
            code: "body_timeout",
            message: "timed out while reading request body".to_string(),
            retry_after: false,
        }
    }

    fn overloaded() -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "overloaded",
            message: "detector queue is full; retry shortly".to_string(),
            retry_after: true,
        }
    }

    fn unavailable() -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            code: "engine_unavailable",
            message: "detector engine is shutting down".to_string(),
            retry_after: true,
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "internal_error",
            message: message.into(),
            retry_after: false,
        }
    }
}

impl From<EngineError> for AppError {
    fn from(error: EngineError) -> Self {
        match error {
            EngineError::Overloaded => Self::overloaded(),
            EngineError::Closed => Self::unavailable(),
            EngineError::Invalid(message) => Self {
                status: StatusCode::BAD_REQUEST,
                code: "invalid_image",
                message,
                retry_after: false,
            },
            EngineError::Internal(message) => {
                tracing::error!(error = %message, "detection failed");
                Self::internal("internal server error")
            }
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let mut response = (
            self.status,
            Json(json!({"error": self.code, "message": self.message})),
        )
            .into_response();
        if self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        }
        response
    }
}
