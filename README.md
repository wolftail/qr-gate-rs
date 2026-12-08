# qr-gate-rs

用 Rust 实现的高并发二维码检测 HTTP 服务。

底层使用微信公开的二维码检测 CNN（`detect.caffemodel` / `detect.prototxt`），
只执行**检测网络**，不执行超分辨率、不解码。支持 OpenCV DNN 和 NCNN 两种推理后端，
CNN 在进程启动时加载并常驻内存。

- 输入：JPEG / PNG / WebP / BMP / TIFF 等 OpenCV 可解码图片
- 输出：`has_qr`、`count`、`score`、检测框
- 高并发：Tokio + axum，固定 worker 线程，有界队列，过载快速失败
- 低 CPU：灰度解码、按尺寸降采样、ARM FP16、NCNN 共享 Net
- macOS / Linux 可运行，提供 Docker 镜像

## 性能

测试机：Apple M1（4P+4E），macOS，OpenCV 4.13，图片 `tests/data/qr2.jpg`（1125x1497，147KB）。

| 后端 | 单请求 | 8 并发吞吐 | P50（并发 8） |
| --- | --- | --- | --- |
| OpenCV + FP16 | ~9.6 ms | ~490–525 req/s | ~14.2 ms |
| **NCNN** | **~6.5–7.0 ms** | **~560–600 req/s** | **~12.5–13.2 ms** |

DNN 单次前向（输入约 16 万像素）：

| 后端 | 耗时 |
| --- | --- |
| OpenCV FP16 | ~5.5 ms |
| NCNN | ~3.1 ms |

> 数字受机器负载和散热影响；NCNN 的优势主要来自 ARM CPU 上更快的前向计算。
> 把 `QR_TARGET_AREA` 从 `160000` 降到 `120000` 还能再快约 20–30%，代价是小二维码召回下降。

## 架构

```text
HTTP (axum / hyper)
      │
      ▼
请求体信号量（限制同时缓冲的图片数量）
      │
      ▼
有界 async-channel（队列满则 503）
      │
      ▼
N 个固定 worker 线程
      ├── OpenCV 后端：每个 worker 一个 cv::dnn::Net（FP16）
      └── NCNN 后端：所有 worker 共享一个 Net，每个请求创建独立 Extractor
```

关键设计：

- **只检测、不解码**：微信检测器找到二维码候选框即可返回，不跑 SR/ZXing。
- **CNN 常驻**：模型只加载一次，不按请求加载。
- **有界队列 + 快速失败**：入队等待超过 100ms 返回 503，避免 CPU/内存被拖死。
- **请求体闸门**：慢上传不会无限占用内存。
- **解码优化**：灰度解码；JPEG 根据原图尺寸选择 1/2、1/4、1/8 DCT 降采样。
- **NCNN 共享 Net**：NCNN 的 `Net` 线程安全，worker 共享权重，按请求创建 `Extractor`，缓存占用更低。

## 快速开始

要求：

- Rust 1.82+（开发测试使用 1.90）
- OpenCV 4.5+（`dnn`、`imgcodecs`、`imgproc`）
- `pkg-config`、`clang` / `libclang`
- 模型目录 `models/wechat_qrcode/`（仓库已包含）

### macOS（默认 OpenCV 后端）

```bash
brew install opencv pkg-config

cd qr-gate-rs
cargo build --release
QR_PORT=8080 ./target/release/qr-gate
```

如果构建时找不到 libclang：

```bash
brew install llvm
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

运行测试：

```bash
cargo test --release
```

### Linux（默认 OpenCV 后端）

```bash
sudo apt-get install -y build-essential pkg-config clang libclang-dev libopencv-dev

cd qr-gate-rs
cargo build --release
QR_PORT=8080 ./target/release/qr-gate
```

### NCNN 后端（可选，性能更好）

需要额外安装 `cmake`、`git`：

```bash
./scripts/build_ncnn.sh
export NCNN_DIR="$PWD/third_party/ncnn-install"
export NCNN_INCLUDE_DIR="$NCNN_DIR/include/ncnn"

cargo build --release --features ncnn
cargo test  --release --features ncnn
QR_PORT=8080 ./target/release/qr-gate
```

或者：

```bash
make ncnn
```

脚本会 clone 固定 commit 的 NCNN，构建 CPU-only 静态库，不需要 Vulkan。
转换好的 `detect.param` / `detect.bin` 已放在 `models/wechat_qrcode/`。

### Docker

```bash
# 默认 OpenCV
docker build -t qr-gate-rust .
docker run --rm -p 18080:8080 --cpus=4 qr-gate-rust

# NCNN 优化版
docker build -f Dockerfile.ncnn -t qr-gate-rust-ncnn .
docker run --rm -p 18080:8080 --cpus=4 qr-gate-rust-ncnn
```

### 模型下载

模型已包含在仓库。需要重新下载并校验 MD5：

```bash
./scripts/download_models.sh
```

## API

### `POST /v1/detect`（别名 `POST /detect`）

请求体为图片原始字节，或 `multipart/form-data`（字段名 `image` 或 `file`）。

```bash
curl -s -X POST \
  -H 'Content-Type: image/jpeg' \
  --data-binary @tests/data/qr2.jpg \
  http://127.0.0.1:8080/v1/detect
```

```json
{
  "has_qr": true,
  "count": 1,
  "score": 0.9873,
  "boxes": [[35.3, 737.1, 185.3, 899.7]],
  "width": 1125,
  "height": 1497,
  "infer_ms": 6.68
}
```

multipart：

```bash
curl -s -F 'image=@tests/data/qr2.jpg' http://127.0.0.1:8080/v1/detect
```

查询参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `threshold` | `0.50` | 置信度阈值，范围 `[0.01, 0.99]` |
| `tile` | `false` | `1` 时整图未命中后做 2x2 分块扫描（最多多 4 次推理） |

响应头包含 `X-Infer-Ms`、`X-Queue-Ms`。

其他端点：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 存活检查 |
| `GET` | `/readyz` | 就绪检查 |
| `GET` | `/metrics` | Prometheus 文本指标 |

错误：

| 状态码 | `error` | 说明 |
| --- | --- | --- |
| `400` | `invalid_image` | 图片损坏或格式不支持 |
| `400` | `missing_image` | multipart 缺少 `image` 字段 |
| `408` | `body_timeout` | 读取请求体超时 |
| `413` | `payload_too_large` | 超过请求体大小限制 |
| `503` | `overloaded` | 推理队列或请求体闸门已满，带 `Retry-After` |

## 配置

全部通过环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `QR_HOST` | `0.0.0.0` | 监听地址 |
| `QR_PORT` | `8080` | 监听端口 |
| `QR_WORKERS` | `min(16, CPU 核数)` | 推理 worker 数；限制 CPU 的首选参数 |
| `QR_QUEUE_SIZE` | `2 * workers` | 有界队列容量 |
| `QR_QUEUE_TIMEOUT_MS` | `100` | 入队等待超时，超时返回 503 |
| `QR_BODY_CONCURRENCY` | `max(8, 2 * workers)` | 同时读取/缓冲请求体的数量 |
| `QR_MAX_BODY_MB` | `12` | 请求体大小上限 |
| `QR_BODY_TIMEOUT_S` | `15` | 读取请求体超时 |
| `QR_THRESHOLD` | `0.50` | 默认置信度阈值 |
| `QR_TARGET_AREA` | `160000` | 检测器输入面积，越小越快、越容易漏小码 |
| `QR_TILE` | `false` | 是否默认开启 2x2 分块兜底 |
| `QR_DNN_FP16` | `true` | OpenCV 后端：ARM FP16，x86 自动 FP32 |
| `QR_OPENCV_THREADS` | `1` | OpenCV 后端的每 worker 线程数 |
| `QR_NCNN_THREADS` | `1` | NCNN 共享 Net 的线程数（仅 `--features ncnn`） |
| `QR_MODEL_DIR` | `models/wechat_qrcode` | 模型目录 |
| `QR_LOG_LEVEL` | `info` | 日志级别 |

只给 2 个核、希望进一步限制 CPU：

```bash
QR_WORKERS=2 QR_QUEUE_SIZE=4 QR_PORT=8080 ./target/release/qr-gate
```

## 精度与边界

1. **有效分辨率约 400x400**：检测器会把整图缩到约 16 万像素。二维码占比越大越稳。
2. **小二维码**：占长边很小时整图可能漏检，使用 `?tile=1` 做 2x2 分块兜底，但最多多 4 倍推理开销。
3. **阈值**：默认 `0.50`；误报敏感可调高到 `0.7–0.9`，漏报敏感可降到 `0.35–0.45`。
4. **只检测不解码**：不返回二维码内容；装饰性二维码图案也可能命中。
5. **旋转/透视**：检测框是轴对齐矩形；轻度旋转通常可以，极端角度或严重模糊不保证。
6. **解码成本**：PNG 解码明显比 JPEG 贵，高吞吐场景优先传 JPEG。

## 项目结构

```text
qr-gate-rs/
├── src/
│   ├── main.rs          # 启动、信号、优雅退出
│   ├── config.rs        # 环境变量配置
│   ├── detector.rs      # 解码 + OpenCV/NCNN 后端抽象
│   ├── ncnn_backend.rs  # 可选 NCNN 后端（共享 Net + Extractor）
│   ├── engine.rs        # 常驻 worker、有界队列、oneshot
│   ├── api.rs           # axum 路由、multipart、错误映射
│   └── metrics.rs       # Prometheus 指标
├── vendor/ncnnrs/       # 带兼容补丁的 NCNN Rust 绑定
├── models/wechat_qrcode/
├── tests/
├── scripts/
│   ├── download_models.sh
│   └── build_ncnn.sh
├── Dockerfile
├── Dockerfile.ncnn
└── Makefile
```

## 许可

- 本项目代码：MIT（`LICENSE`）。
- 微信二维码模型：Apache-2.0，版权归 THL A29 Limited / Tencent；
  完整许可见 `LICENSE.wechat`，来源见 `NOTICE`。
- 可选 NCNN 后端：NCNN 为 BSD-3-Clause；`vendor/ncnnrs` 为 MIT。
