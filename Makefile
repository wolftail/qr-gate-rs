CARGO ?= cargo
BIN = ./target/release/qr-gate

.PHONY: build run ncnn test fmt docker

build: ncnn

run:
	$(BIN) --foreground

ncnn:
	./scripts/build_ncnn.sh
	NCNN_DIR="$(CURDIR)/third_party/ncnn-install" \
	NCNN_INCLUDE_DIR="$(CURDIR)/third_party/ncnn-install/include/ncnn" \
	$(CARGO) build --release

test:
	NCNN_DIR="$(CURDIR)/third_party/ncnn-install" \
	NCNN_INCLUDE_DIR="$(CURDIR)/third_party/ncnn-install/include/ncnn" \
	$(CARGO) test --release

fmt:
	$(CARGO) fmt

docker:
	docker build -t qr-gate-rust .
