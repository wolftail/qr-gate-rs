CARGO ?= cargo
BIN = ./target/release/qr-gate

.PHONY: build build-opencv run ncnn test test-opencv fmt docker docker-ncnn

build: ncnn

build-opencv:
	$(CARGO) build --release --no-default-features

run:
	$(BIN) --foreground

ncnn:
	./scripts/build_ncnn.sh
	NCNN_DIR="$(CURDIR)/third_party/ncnn-install" \
	NCNN_INCLUDE_DIR="$(CURDIR)/third_party/ncnn-install/include/ncnn" \
	$(CARGO) build --release --features ncnn

test:
	NCNN_DIR="$(CURDIR)/third_party/ncnn-install" \
	NCNN_INCLUDE_DIR="$(CURDIR)/third_party/ncnn-install/include/ncnn" \
	$(CARGO) test --release

test-opencv:
	$(CARGO) test --release --no-default-features

fmt:
	$(CARGO) fmt

docker:
	docker build -t qr-gate-rust .

docker-ncnn:
	docker build -f Dockerfile.ncnn -t qr-gate-rust-ncnn .
