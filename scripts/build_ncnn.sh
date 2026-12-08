#!/bin/sh
# Build a minimal CPU-only static NCNN and install headers under
# third_party/ncnn-install.  The converted model is already in models/.
set -eu
cd "$(dirname "$0")/.."

COMMIT="${NCNN_COMMIT:-71c7b46a62f3ab6705ac3c8abc2a1aa9030812eb}"
ROOT="$PWD/third_party"
SRC="$ROOT/ncnn"
BUILD="$ROOT/ncnn-build"
PREFIX="$ROOT/ncnn-install"

if [ ! -f "$PREFIX/lib/libncnn.a" ]; then
    mkdir -p "$ROOT"
    if [ ! -d "$SRC" ]; then
        git clone https://github.com/Tencent/ncnn.git "$SRC"
    fi
    git -C "$SRC" fetch --depth 1 origin "$COMMIT" || true
    git -C "$SRC" checkout "$COMMIT"

    cmake -S "$SRC" -B "$BUILD" \
        -DCMAKE_BUILD_TYPE=Release \
        -DNCNN_VULKAN=OFF \
        -DNCNN_OPENMP=OFF \
        -DNCNN_C_API=ON \
        -DNCNN_BUILD_TOOLS=OFF \
        -DNCNN_BUILD_EXAMPLES=OFF \
        -DNCNN_BUILD_BENCHMARK=OFF \
        -DNCNN_BUILD_TESTS=OFF

    JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
    cmake --build "$BUILD" --target ncnn -j "$JOBS"

    mkdir -p "$PREFIX/lib" "$PREFIX/include/ncnn"
    cp "$BUILD/src/libncnn.a" "$PREFIX/lib/"
    cp "$SRC/src/c_api.h" "$SRC/src/gpu.h" \
       "$BUILD/src/platform.h" "$BUILD/src/ncnn_export.h" \
       "$PREFIX/include/ncnn/"
fi

echo "NCNN ready:"
echo "  export NCNN_DIR=\"$PREFIX\""
echo "  export NCNN_INCLUDE_DIR=\"$PREFIX/include/ncnn\""
echo "  cargo build --release --features ncnn"
