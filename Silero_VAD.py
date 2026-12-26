"""Silero_VAD.py - main.py 전용 models/silero_vad/silero_vad_cpp 래퍼"""
from __future__ import annotations

import glob
import importlib.util
import os
from typing import Any, Optional

_NATIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "silero_vad")
_CPP_MOD: Any = None


def _load_native() -> Any:
    global _CPP_MOD
    if _CPP_MOD is not None:
        return _CPP_MOD

    import subprocess
    import sys
    import sysconfig

    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = os.path.join(_NATIVE_DIR, f"silero_vad_cpp{ext}")

    if not os.path.isfile(so_path):
        build_sh = os.path.join(_NATIVE_DIR, "build.sh")
        if os.name != "posix" or not os.path.isfile(build_sh):
            raise RuntimeError(f"silero_vad_cpp 모듈({so_path})이 없습니다. 현재 환경용 빌드가 필요합니다.")
        # 외부 경로의 가상환경(~/.venv 등)에서도 현재 실행 중인 Python을 그대로 쓰도록 지정
        env = {**os.environ, "PYTHON": sys.executable}
        subprocess.run(["bash", build_sh], check=True, env=env)

    import onnxruntime  # noqa: F401  # 공유 런타임 선로드

    spec = importlib.util.spec_from_file_location("silero_vad_cpp", so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"모듈 스펙 생성 실패: {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CPP_MOD = mod
    return mod


def _find_onnx(filename: str = "silero_vad.onnx") -> Optional[str]:
    local = os.path.join(_NATIVE_DIR, filename)
    if os.path.isfile(local):
        return local
    spec = importlib.util.find_spec("silero_vad")
    if spec and spec.submodule_search_locations:
        cand = os.path.join(list(spec.submodule_search_locations)[0], "data", filename)
        if os.path.isfile(cand):
            return cand
    return None


class SileroVADDetector:
    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = float(os.environ.get("OMRID_VAD_THRESHOLD", "0.50")),
        min_silence_duration_ms: int = int(os.environ.get("OMRID_MIN_SILENCE_MS", "350")),
        speech_pad_ms: int = int(os.environ.get("OMRID_SPEECH_PAD_MS", "300")),
        min_speech_ms: int = int(os.environ.get("OMRID_MIN_SPEECH_MS", "300")),
        min_rms: float = float(os.environ.get("OMRID_VAD_MIN_RMS", "0.005")),
    ):
        onnx_path = _find_onnx()
        if not onnx_path:
            raise FileNotFoundError("Silero VAD ONNX 모델(silero_vad.onnx)을 찾을 수 없습니다.")

        self._native = _load_native().SileroVADDetector(
            sample_rate=sample_rate,
            threshold=float(threshold),
            min_silence_duration_ms=int(min_silence_duration_ms),
            speech_pad_ms=int(speech_pad_ms),
            min_speech_ms=int(min_speech_ms),
            min_rms=float(min_rms),
            model_path=onnx_path,
            num_threads=int(os.environ.get("OMRID_VAD_THREADS", "1")),
        )
        self.step = self._native.step
        self.reset = self._native.reset
