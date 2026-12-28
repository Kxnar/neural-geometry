#!/bin/sh
set -eu
cd "$(dirname "$0")"
clang --target=wasm32 -msimd128 -O3 -nostdlib -fno-builtin -Wl,--no-entry,--export-all,--strip-all,--threads=2 -o network.wasm network.c
chmod 644 network.wasm
