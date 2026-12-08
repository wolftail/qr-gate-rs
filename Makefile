CARGO ?= cargo
BIN = ./target/release/qr-gate

.PHONY: build run ncnn test fmt docker docker-ncnn

build:
	$(CARGO) build --release

run:
	$(BIN)

ncnn:
	./scripts/build_ncnn.sh
	NCNN_DIR="$(CURDIR)/third_party/ncnn-install" \
	NCNN_INCLUDE_DIR="$(CURDIR)/third_party/ncnn-install/include/ncnn" \
	$(CARGO) build --release --features ncnn

test:
	$(CARGO) test --release

fmt:
	$(CARGO) fmt

docker:
	docker build -t qr-gate-rust .

docker-ncnn:
	docker build -f Dockerfile.ncnn -t qr-gate-rust-ncnn .
