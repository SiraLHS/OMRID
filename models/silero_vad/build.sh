#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
PY="${PYTHON:-$([[ -x "$ROOT/.venv/bin/python" ]] && echo "$ROOT/.venv/bin/python" || command -v python3)}"

if ! "$PY" -c "import pybind11" >/dev/null 2>&1; then
    "$PY" -m pip install -q pybind11
fi

read -r -a PYBIND_FLAGS < <("$PY" -m pybind11 --includes)
EXT_SUFFIX="$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"
ORT_VER="$("$PY" -c "import onnxruntime; print(onnxruntime.__version__)")"
ORT_CAPI="$("$PY" -c "import os, onnxruntime; print(os.path.join(os.path.dirname(onnxruntime.__file__), 'capi'))")"

case "$(uname -m)" in
    aarch64|arm64) ORT_ARCH="aarch64"; ARCH_FLAG="-mcpu=native" ;;
    x86_64|amd64)  ORT_ARCH="x64";     ARCH_FLAG="-march=native" ;;
    *)             ORT_ARCH="";        ARCH_FLAG="" ;;
esac

CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/omrid-ort"
ORT_BASE="${ORT_DIR:-$CACHE/onnxruntime-linux-${ORT_ARCH}-${ORT_VER}}"
ORT_INC=""
for d in "$ORT_BASE/include" "$ORT_BASE" /usr/include/onnxruntime /usr/local/include/onnxruntime; do
    if [[ -f "$d/onnxruntime_cxx_api.h" ]]; then
        ORT_INC="$d"
        break
    fi
done

ORT_LIB="$(find "$ORT_CAPI" -maxdepth 1 \( -name 'libonnxruntime.so' -o -name 'libonnxruntime.so.[0-9]*' \) 2>/dev/null | sort -V | head -n 1 || true)"
if [[ -z "$ORT_LIB" ]]; then
    ORT_LIB="$(find "$ORT_BASE/lib" -maxdepth 1 \( -name 'libonnxruntime.so' -o -name 'libonnxruntime.so.[0-9]*' \) 2>/dev/null | sort -V | tail -n 1 || true)"
fi

if [[ -z "$ORT_INC" || -z "$ORT_LIB" ]]; then
    [[ -z "$ORT_ARCH" ]] && { echo "[error] ORT_DIR 지정 필요" >&2; exit 1; }
    mkdir -p "$CACHE"
    curl -fSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-${ORT_ARCH}-${ORT_VER}.tgz" | tar -xz -C "$CACHE"
    [[ -z "$ORT_INC" ]] && ORT_INC="$ORT_BASE/include"
    if [[ -z "$ORT_LIB" ]]; then
        ORT_LIB="$(find "$ORT_BASE/lib" -maxdepth 1 \( -name 'libonnxruntime.so' -o -name 'libonnxruntime.so.[0-9]*' \) 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
fi

if [[ ! -f "$ORT_INC/onnxruntime_cxx_api.h" || -z "$ORT_LIB" ]]; then
    echo "[error] ORT 헤더($ORT_INC) 또는 라이브러리($ORT_LIB) 확인 실패" >&2
    exit 1
fi

ORT_REAL="$(readlink -f "$ORT_LIB")"
ORT_LIB_DIR="$(dirname "$ORT_REAL")"
ORT_REAL_BASE="$(basename "$ORT_REAL")"
ORT_SONAME="$(readelf -d "$ORT_REAL" 2>/dev/null | sed -n 's/.*SONAME.*\[\(.*\)\].*/\1/p' | head -n 1 || true)"
ORT_SONAME="${ORT_SONAME:-libonnxruntime.so.1}"
if [[ "$ORT_REAL_BASE" != "$ORT_SONAME" && ! -e "$ORT_LIB_DIR/$ORT_SONAME" ]]; then
    ln -sfn "$ORT_REAL_BASE" "$ORT_LIB_DIR/$ORT_SONAME"
fi

OUT="$DIR/silero_vad_cpp${EXT_SUFFIX}"

g++ -O3 -std=c++17 -fPIC -shared $ARCH_FLAG -Wall -Wextra \
    "${PYBIND_FLAGS[@]}" -I"$ORT_INC" "$DIR/silero_vad.cpp" \
    -L"$ORT_LIB_DIR" -l:"$ORT_REAL_BASE" -Wl,--disable-new-dtags,-rpath,"$ORT_LIB_DIR" -pthread -o "$OUT"

"$PY" -c "import importlib.util, sys, onnxruntime; s=importlib.util.spec_from_file_location('silero_vad_cpp', sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)" "$OUT"
echo "[ok] $OUT"
