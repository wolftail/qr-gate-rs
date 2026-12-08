#!/bin/sh
# Download the official WeChat QR detector models used by qr-gate.
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/wechat_qrcode
cd models/wechat_qrcode

base="https://raw.githubusercontent.com/WeChatCV/opencv_3rdparty/wechat_qrcode"

md5_of() {
    if command -v md5sum >/dev/null 2>&1; then
        md5sum "$1" | awk '{print $1}'
    else
        md5 -q "$1"
    fi
}

download() {
    name="$1"
    expected="$2"
    if [ -f "$name" ] && [ "$(md5_of "$name")" = "$expected" ]; then
        echo "ok      $name"
        return
    fi
    echo "fetch   $name"
    curl -fL --retry 3 --retry-delay 1 -o "$name.tmp" "$base/$name"
    mv "$name.tmp" "$name"
    actual=$(md5_of "$name")
    if [ "$actual" != "$expected" ]; then
        echo "checksum mismatch for $name: $actual != $expected" >&2
        exit 1
    fi
    echo "ok      $name"
}

download detect.prototxt   6fb4976b32695f9f5c6305c19f12537d
download detect.caffemodel 238e2b2d6f3c18d6c3a30de0c31e23cf
download sr.prototxt       69db99927a70df953b471daaba03fbef
download sr.caffemodel     cbfcd60361a73beb8c583eea7e8e6664
