# Build stage.  The opencv crate generates FFI bindings with libclang and
# links against the system OpenCV through pkg-config.
FROM rust:1.90-bookworm AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        pkg-config clang libclang-dev libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY vendor ./vendor
COPY src ./src
RUN cargo build --release --no-default-features

# Runtime stage.  libopencv-dev is used here because the binary currently
# links the whole pkg-config opencv4 set; it keeps the image simple and works
# across Debian/Ubuntu OpenCV 4.x.
FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libopencv-dev libgomp1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/target/release/qr-gate /usr/local/bin/qr-gate
COPY models ./models

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
ENV QR_HOST=0.0.0.0 \
    QR_PORT=8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8080/healthz >/dev/null || exit 1

CMD ["qr-gate", "--foreground"]
