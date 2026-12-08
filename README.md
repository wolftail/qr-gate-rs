# qr-gate-rs

[![release](https://github.com/wolftail/qr-gate-rs/actions/workflows/release.yml/badge.svg)](https://github.com/wolftail/qr-gate-rs/actions/workflows/release.yml)

用 Rust 实现的高并发二维码检测 / 解码 HTTP 服务。

底层使用微信公开的二维码检测 CNN（已转换为 NCNN 模型），
只执行**检测网络**，不执行超分辨率。检测到的候选框可以再用 quirc 解码出二维码内容。
使用 NCNN 推理，CNN 在进程启动时加载并常驻内存。
OpenCV DNN 推理后端已删除；OpenCV 仅用于图片解码和缩放。

- 输入：JPEG / PNG / WebP / BMP / TIFF 等 OpenCV 可解码图片
- 输出：是否包含二维码、检测框；解码接口额外返回二维码文本
- 高并发：Tokio + axum，固定 worker 线程，有界队列，过载快速失败
- 低 CPU：灰度解码、按尺寸降采样、NCNN 共享 Net
- TOML 配置文件 + 默认参数；默认后台运行，支持 PID/日志文件
- macOS / Linux 可运行，提供 Docker 镜像

## 性能

测试机：Apple M1（4P+4E），macOS，OpenCV 4.13，图片 `tests/data/qr2.jpg`（1125x1497，147KB）。

| 单请求 | 8 并发吞吐 | P50（并发 8） |
| --- | --- | --- |
| **~6.5–7.0 ms** | **~560–600 req/s** | **~12.5–13.2 ms** |

DNN 单次前向（输入约 16 万像素）：约 **3.1 ms**。

> 数字受机器负载和散热影响；NCNN 的优势主要来自 ARM CPU 上更快的前向计算。
> `QR_TARGET_AREA=120000` 可再快约 20–30%，代价是小二维码召回下降。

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
      └── 所有 worker 共享一个 NCNN Net，每个请求创建独立 Extractor
      │
      ▼
/v1/detect：只返回检测框
/v1/decode：对检测框 crop 后交给 quirc 解码
```

关键设计：

- **只检测、不解码**：`/v1/detect` 只跑微信检测器，不跑 SR/ZXing。
- **按需解码**：`/v1/decode` 在检测到候选框后，对每个框裁剪并加 padding，用
  [quircs](https://crates.io/crates/quircs) 解码；没有二维码的图片不会产生解码开销。
- **CNN 常驻**：模型只加载一次，不按请求加载。
- **有界队列 + 快速失败**：入队等待超过 100ms 返回 503，避免 CPU/内存被拖死。
- **请求体闸门**：慢上传不会无限占用内存。
- **解码优化**：灰度解码；JPEG 根据原图尺寸选择 1/2、1/4、1/8 DCT 降采样。
- **NCNN 共享 Net**：NCNN 的 `Net` 线程安全，worker 共享权重，按请求创建 `Extractor`。

## 快速开始

要求：

- Rust 1.88+（开发测试使用 1.90）
- OpenCV 4.5+（只使用 `imgcodecs`、`imgproc` 做图片解码/缩放）
- `pkg-config`、`clang` / `libclang`
- `cmake`、`git`（构建 NCNN 依赖）
- NCNN 模型文件（仓库 `models/wechat_qrcode/`，编译时嵌入二进制）

### macOS

```bash
brew install opencv@4 pkg-config cmake git

export PKG_CONFIG_PATH="$(brew --prefix opencv@4)/lib/pkgconfig:$PKG_CONFIG_PATH"

cd qr-gate-rs
./scripts/build_ncnn.sh
export NCNN_DIR="$PWD/third_party/ncnn-install"
export NCNN_INCLUDE_DIR="$NCNN_DIR/include/ncnn"

cargo build --release

# 第一次调试建议前台运行
QR_PORT=18080 ./target/release/qr-gate --foreground

# 默认后台运行（日志 qr-gate.log，PID qr-gate.pid）
QR_PORT=18080 ./target/release/qr-gate
```

> Docker 内部仍使用 8080；本机默认改为 18080，避免与常见本地服务冲突。

`build_ncnn.sh` 会 clone 固定 commit 的 NCNN，编译 CPU-only 静态库，不需要 Vulkan。
也可以直接：

```bash
make build
```

运行测试：

```bash
cargo test --release
```

如果构建时找不到 libclang：

```bash
brew install llvm
export LIBCLANG_PATH="$(brew --prefix llvm)/lib"
```

### Linux

```bash
sudo apt-get install -y build-essential pkg-config clang libclang-dev \
  libopencv-dev cmake git

cd qr-gate-rs
./scripts/build_ncnn.sh
export NCNN_DIR="$PWD/third_party/ncnn-install"
export NCNN_INCLUDE_DIR="$NCNN_DIR/include/ncnn"

cargo build --release

# 前台调试
QR_PORT=18080 ./target/release/qr-gate --foreground

# 默认后台运行
QR_PORT=18080 ./target/release/qr-gate
```

### Docker

```bash
docker build -t qr-gate-rust .
docker run --rm -p 18080:8080 --cpus=4 qr-gate-rust
```

### 发布版本（GitHub Actions）

推送 `v*` tag 会触发 [release workflow](.github/workflows/release.yml)：

```bash
git tag v0.1.12
git push origin v0.1.12
```

工作流会在以下 runner 上构建 release 二进制：

- `ubuntu-22.04`：Linux x86_64
- `macos-latest`：macOS arm64（Apple Silicon）
- `macos-15-intel`：macOS x86_64（Intel）

每个产物是一个压缩包，包含：

- `qr-gate` 可执行文件
- `qr-gate.example.toml`
- README、LICENSE、NOTICE

也可以在 Actions 页面手动触发 `workflow_dispatch`；手动触发只上传 artifacts，不创建 Release。

> Release 包里的二进制仍动态链接系统 OpenCV：Linux 需要安装 `libopencv`，macOS 需要
> `brew install opencv@4`。NCNN 已经静态链接进二进制。

### 模型嵌入

NCNN 的 `detect.param` / `detect.bin` 通过 `include_bytes!` 在编译时嵌入二进制，
运行时不需要 `models/` 目录，也不需要通过 `QR_MODEL_DIR` 指定路径。

## 配置与后台运行

默认读取当前目录的 `qr-gate.toml`；没有该文件时使用内置默认参数。

```bash
cp qr-gate.example.toml qr-gate.toml
./target/release/qr-gate --check          # 打印最终生效配置
./target/release/qr-gate --config /etc/qr-gate.toml
```

优先级（后面的覆盖前面的）：

```text
内置默认值 < 环境变量 < TOML 文件 < 命令行 --foreground
```

`qr-gate.toml` 示例：

```toml
host = "0.0.0.0"
port = 18080
workers = 8
queue_size = 16
body_concurrency = 16
max_body_mb = 12
threshold = 0.50
target_area = 160000

# 默认后台运行；systemd/Docker 建议 false
daemon = true
pid_file = "qr-gate.pid"
log_file = "qr-gate.log"
```

默认行为：

```bash
./target/release/qr-gate
# 立即返回，后台运行
# PID: qr-gate.pid
# 日志: qr-gate.log
```

停止：

```bash
kill "$(cat qr-gate.pid)"
```

前台运行（Docker、systemd、调试）：

```bash
./target/release/qr-gate --foreground
# 或者配置 daemon = false
```

命令行参数：

| 参数 | 说明 |
| --- | --- |
| `-c, --config <FILE>` | 指定 TOML 配置文件；也支持 `QR_CONFIG` 环境变量 |
| `-f, --foreground` | 强制前台运行，覆盖配置里的 `daemon = true` |
| `--check` | 打印最终生效配置并退出 |

Docker 镜像已经使用 `--foreground`，不会在容器内 fork。

## API

### `POST /v1/detect`（别名 `POST /detect`）

只做检测，速度最快。请求体为图片原始字节，或 `multipart/form-data`
（字段名 `image` 或 `file`）。

```bash
curl -s -X POST \
  -H 'Content-Type: image/jpeg' \
  --data-binary @tests/data/qr2.jpg \
  http://127.0.0.1:18080/v1/detect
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

### `POST /v1/decode`（别名 `POST /decode`）

检测并解码，返回二维码文本：

```bash
curl -s -X POST \
  -H 'Content-Type: image/png' \
  --data-binary @/tmp/real_qr.png \
  http://127.0.0.1:18080/v1/decode
```

```json
{
  "has_qr": true,
  "count": 1,
  "decoded_count": 1,
  "contents": ["https://example.com/hello"],
  "boxes": [[71.7, 71.5, 348.2, 357.5]],
  "width": 420,
  "height": 420,
  "infer_ms": 4.91
}
```

- `contents` 可能为空数组：检测器找到了二维码候选框，但 quirc 无法解码（严重模糊、
  艺术化二维码、遮挡等）。此时 `has_qr` 仍为 `true`。
- 没有检测到候选框时不会运行 quirc，`contents` 为空。

查询参数（两个接口都支持）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `threshold` | `0.50` | 置信度阈值，范围 `[0.01, 0.99]` |
| `tile` | `false` | `1` 时整图未命中后做 2x2 分块扫描（最多多 4 次推理） |

响应头包含 `X-Infer-Ms`、`X-Queue-Ms`，解码接口额外包含 `X-Decoded-Count`。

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

## 配置项

TOML 字段名与下表环境变量一一对应（例如 `QR_MAX_BODY_MB` 对应 `max_body_mb`，
`QR_TILE` 对应 `tile`）。

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `QR_HOST` | `0.0.0.0` | 监听地址 |
| `QR_PORT` | `18080` | 监听端口 |
| `QR_WORKERS` | `min(16, CPU 核数)` | 推理 worker 数；限制 CPU 的首选参数 |
| `QR_QUEUE_SIZE` | `2 * workers` | 有界队列容量 |
| `QR_QUEUE_TIMEOUT_MS` | `100` | 入队等待超时，超时返回 503 |
| `QR_BODY_CONCURRENCY` | `max(8, 2 * workers)` | 同时读取/缓冲请求体的数量 |
| `QR_MAX_BODY_MB` | `12` | 请求体大小上限 |
| `QR_BODY_TIMEOUT_S` | `15` | 读取请求体超时 |
| `QR_THRESHOLD` | `0.50` | 默认置信度阈值 |
| `QR_TARGET_AREA` | `160000` | 检测器输入面积，越小越快、越容易漏小码 |
| `QR_TILE` | `false` | 是否默认开启 2x2 分块兜底 |
| `QR_NCNN_THREADS` | `1` | NCNN 共享 Net 的线程数 |
| `QR_LOG_LEVEL` | `info` | 日志级别 |
| `QR_DAEMON` | `true` | 是否后台运行 |
| `QR_PID_FILE` | `qr-gate.pid` | PID 文件 |
| `QR_LOG_FILE` | `qr-gate.log` | 后台日志文件 |

只给 2 个核、希望进一步限制 CPU：

```bash
QR_WORKERS=2 QR_QUEUE_SIZE=4 QR_PORT=18080 ./target/release/qr-gate
```

## 精度与边界

1. **有效分辨率约 400x400**：检测器会把整图缩到约 16 万像素。二维码占比越大越稳。
2. **小二维码**：占长边很小时整图可能漏检，使用 `?tile=1` 做 2x2 分块兜底，但最多多 4 倍推理开销。
3. **阈值**：默认 `0.50`；误报敏感可调高到 `0.7–0.9`，漏报敏感可降到 `0.35–0.45`。
4. **检测 vs 解码**：`/v1/detect` 只回答有没有；`/v1/decode` 返回可解码的文本。
   quirc 解码失败时 `contents` 为空，但 `has_qr` 仍可能为 `true`。
5. **旋转/透视**：检测框是轴对齐矩形；轻度旋转通常可以，极端角度或严重模糊不保证。
6. **解码成本**：PNG 解码明显比 JPEG 贵，高吞吐场景优先传 JPEG。

## 项目结构

```text
qr-gate-rs/
├── src/
│   ├── main.rs          # 启动、信号、优雅退出
│   ├── config.rs        # TOML + 环境变量配置
│   ├── detector.rs      # 解码 + 检测 + quirc 内容解码
│   ├── ncnn_backend.rs  # NCNN 后端（共享 Net + Extractor）
│   ├── engine.rs        # 常驻 worker、有界队列、oneshot
│   ├── api.rs           # axum 路由、multipart、错误映射
│   └── metrics.rs       # Prometheus 指标
├── vendor/ncnnrs/       # 带兼容补丁的 NCNN Rust 绑定
├── models/wechat_qrcode/  # detect.param / detect.bin（编译时嵌入）
├── tests/
├── scripts/
│   └── build_ncnn.sh
├── qr-gate.example.toml # 配置示例
├── .github/workflows/release.yml
├── Dockerfile           # NCNN 镜像
└── Makefile
```

## 许可

- 本项目代码：MIT OR Apache-2.0（`LICENSE-MIT` / `LICENSE`）。
- 微信二维码模型：Apache-2.0，版权归 THL A29 Limited / Tencent；
  完整许可见 `LICENSE.wechat`，来源见 `NOTICE`。
- NCNN：BSD-3-Clause；`vendor/ncnnrs`：MIT；`quircs`：MIT。
