"""Silero_VAD.py - Streaming Silero voice activity detection with ONNX Runtime(ONNX Runtime 기반 스트리밍 Silero 음성 활동 감지 모듈)

[Implementation(구현)]
- Runs the Silero VAD ONNX model using ONNX Runtime.(Silero VAD ONNX 모델을 ONNX Runtime으로 실행)
- Uses one thread by default and attempts to disable thread spinning.(기본적으로 스레드 1개를 사용하며 스레드 spinning 비활성화를 시도)
- Reuses a pre-allocated model input buffer and processes audio frame by frame.(사전 할당된 모델 입력 버퍼를 재사용하고 오디오를 프레임 단위로 처리)
- At 16 kHz, each frame contains 512 samples (32 ms); at 8 kHz, 256 samples.(16kHz에서 한 프레임은 512샘플(32ms), 8kHz에서는 256샘플)
- Default thresholds, durations, and thread count can be changed via environment variables.(임계값, 시간 및 스레드 수의 기본값은 환경변수로 변경 가능)
"""
from __future__ import annotations

import importlib.util
import os
from collections import deque
from typing import Any, Optional, Union

import numpy as np

# Default speech threshold: 0.50(기본 음성 판정 임계값: 0.50)
DEFAULT_VAD_THRESHOLD = float(os.environ.get("OMRID_VAD_THRESHOLD", "0.50"))
# Default silence duration: 350 ms(기본 침묵 판정 대기 시간: 350ms)
DEFAULT_MIN_SILENCE_MS = int(os.environ.get("OMRID_MIN_SILENCE_MS", "350"))
# Default pre-roll buffer: 300 ms(기본 발화 전 앞여백 버퍼: 300ms)
DEFAULT_SPEECH_PAD_MS = int(os.environ.get("OMRID_SPEECH_PAD_MS", "300"))
# Default minimum speech duration: 300 ms(기본 최소 유효 발화 길이: 300ms)
DEFAULT_MIN_SPEECH_MS = int(os.environ.get("OMRID_MIN_SPEECH_MS", "300"))
# Default minimum RMS: 0.005(기본 최소 RMS: 0.005)
DEFAULT_MIN_RMS = float(os.environ.get("OMRID_VAD_MIN_RMS", "0.005"))
# Default ONNX thread count: 1(기본 ONNX 스레드 수: 1)
DEFAULT_VAD_THREADS = int(os.environ.get("OMRID_VAD_THREADS", "1"))


def _find_silero_data_file(filename: str = "silero_vad.onnx") -> Optional[str]:
    """Find the specified ONNX data file inside the silero_vad package.(silero_vad 패키지 내부에서 지정된 ONNX 데이터 파일을 탐색)"""
    try:
        spec = importlib.util.find_spec("silero_vad")
        if spec and spec.submodule_search_locations:
            candidate = os.path.join(list(spec.submodule_search_locations)[0], "data", filename)
            if os.path.isfile(candidate):
                return candidate
    except Exception:
        pass
    return None


class SileroVADDetector:
    """Detect streaming speech segments using Silero VAD.(Silero VAD를 사용하여 스트리밍 음성 구간을 감지)
    Speech probabilities are evaluated per frame: 512 samples at 16 kHz, or 256 samples at 8 kHz, both corresponding to 32 ms.
    (프레임별 음성 확률을 계산. 16kHz에서는 512샘플, 8kHz에서는 256샘플이며 두 경우 모두 32ms)
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = DEFAULT_VAD_THRESHOLD,
        min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_MS,
        speech_pad_ms: int = DEFAULT_SPEECH_PAD_MS,
        min_speech_ms: int = DEFAULT_MIN_SPEECH_MS,
        min_rms: float = DEFAULT_MIN_RMS,
        neg_threshold: Optional[float] = None,
        model_path: Optional[str] = None,
        **kwargs: Any,
    ):
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Silero VAD는 8000Hz 또는 16000Hz만 지원합니다 (입력: {sample_rate})")

        self.sample_rate = sample_rate
        self.chunk_samples = self.frame_size = 512 if sample_rate == 16000 else 256
        self._context_samples = 64 if sample_rate == 16000 else 32
        self.threshold = float(threshold)
        self.neg_threshold = (
            float(neg_threshold) if neg_threshold is not None else max(self.threshold - 0.15, 0.35)
        )
        self.min_rms = float(min_rms)

        self.min_silence_samples = int(sample_rate * (min_silence_duration_ms / 1000.0))
        self.min_speech_samples = int(sample_rate * (min_speech_ms / 1000.0))
        self.pad_chunks = max(
            1, int(np.ceil((speech_pad_ms / 1000.0) / (self.chunk_samples / sample_rate)))
        )

        # Backend state ("onnx")(백엔드 상태)
        self.backend: str = "onnx"
        self._ort_session: Any = None
        self._ort_state: Optional[np.ndarray] = None
        self._ort_input: Optional[np.ndarray] = None
        self._ort_sr: Optional[np.ndarray] = None

        self._init_backend(model_path)

        self._preroll: deque[np.ndarray] = deque(maxlen=self.pad_chunks)
        self._speech_buffer: list[np.ndarray] = []
        self._remainder: np.ndarray = np.empty(0, dtype=np.float32)
        self.is_speaking: bool = False
        self._silence_samples: int = 0
        self._speech_samples: int = 0
        self.segment_count: int = 0

    def _init_backend(self, path: Optional[str]) -> None:
        """Initialize the ONNX Runtime session.(ONNX Runtime 세션을 초기화)"""
        import onnxruntime

        onnx_path = path if (path and os.path.isfile(path)) else _find_silero_data_file("silero_vad.onnx")
        if not onnx_path or not os.path.isfile(onnx_path):
            raise FileNotFoundError(
                f"Silero VAD ONNX 모델 파일을 찾을 수 없습니다: {path or 'silero_vad.onnx'}"
            )

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = DEFAULT_VAD_THREADS
        opts.intra_op_num_threads = DEFAULT_VAD_THREADS
        opts.log_severity_level = 3
        try:
            # Disable ONNX thread spinning when supported(지원되는 경우 ONNX 스레드 대기 중 spinning 비활성화)
            # to reduce CPU contention with other inference tasks(다른 추론 작업과의 CPU 경합을 줄이기 위함)
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass
        providers = (
            ["CPUExecutionProvider"]
            if "CPUExecutionProvider" in onnxruntime.get_available_providers()
            else None
        )
        self._ort_session = onnxruntime.InferenceSession(
            onnx_path, providers=providers, sess_options=opts
        )
        self._ort_state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ort_input = np.zeros(
            (1, self._context_samples + self.chunk_samples), dtype=np.float32
        )
        self._ort_sr = np.array(self.sample_rate, dtype=np.int64)
        self.backend = "onnx"

    def _reset_model_states(self) -> None:
        if self._ort_state is not None:
            self._ort_state.fill(0.0)
        if self._ort_input is not None:
            self._ort_input.fill(0.0)

    def reset(self) -> None:
        """Reset the model state and audio buffers.(모델 상태와 오디오 버퍼를 초기화)"""
        self._reset_model_states()
        self._preroll.clear()
        self._speech_buffer.clear()
        self._remainder = np.empty(0, dtype=np.float32)
        self.is_speaking = False
        self._silence_samples = 0
        self._speech_samples = 0

    def _infer_speech_prob(self, frame: np.ndarray) -> float:
        """Return the speech probability for one frame.(한 프레임에 대한 음성 확률을 반환)"""
        ctx = self._context_samples
        ort_in = self._ort_input
        assert ort_in is not None and self._ort_state is not None and self._ort_sr is not None
        ort_in[0, :ctx] = ort_in[0, -ctx:]
        ort_in[0, ctx:] = frame
        out, self._ort_state = self._ort_session.run(
            None, {"input": ort_in, "state": self._ort_state, "sr": self._ort_sr}
        )
        return float(out[0, 0])

    def _is_speech(self, frame: np.ndarray, prob: float, is_active: bool) -> bool:
        """Determine whether a frame contains speech using its probability and RMS.(프레임의 음성 확률과 RMS를 이용해 발화 여부를 판정)

        - If min_rms is positive, reject frames below that RMS threshold.(min_rms가 0보다 크면 해당 RMS 임계값보다 낮은 프레임을 제외)
        - Use threshold before speech begins and neg_threshold while speech is active.(발화 전에는 threshold, 발화 중에는 neg_threshold를 사용)
        - Defaults(기본값): threshold=0.50 and neg_threshold=max(threshold - 0.15, 0.35).
          The thresholds may be changed by configuration or constructor arguments.(임계값은 설정 또는 생성자 인자로 변경 가능)"""
        
        if self.min_rms > 0.0:
            if float(np.dot(frame, frame)) < (self.min_rms * self.min_rms) * len(frame):
                return False

        target_th = self.neg_threshold if is_active else self.threshold
        return prob >= target_th

    def _process_frame(self, frame: np.ndarray) -> Optional[np.ndarray]:
        prob = self._infer_speech_prob(frame)
        is_speech = self._is_speech(frame, prob, self.is_speaking)

        if not self.is_speaking:
            if is_speech:
                self.is_speaking = True
                self._silence_samples = 0
                self._speech_samples = len(frame)
                self._speech_buffer = list(self._preroll)
                self._speech_buffer.append(frame)
                self._preroll.clear()
            else:
                self._preroll.append(frame)
            return None

        self._speech_buffer.append(frame)
        self._speech_samples += len(frame)

        if is_speech:
            self._silence_samples = 0
            return self._finalize() if self._speech_samples >= self.sample_rate * 30 else None

        self._silence_samples += len(frame)
        if self._silence_samples >= self.min_silence_samples:
            return self._finalize()
        return None

    def _finalize(self) -> Optional[np.ndarray]:
        net_speech_samples = self._speech_samples - self._silence_samples
        if not self._speech_buffer or (net_speech_samples < self.min_speech_samples):
            # Discard empty or shorter-than-minimum segments(비어 있거나 최소 길이보다 짧은 발화 구간은 폐기)
            # and retain available frames in the pre-roll buffer(사용 가능한 프레임은 앞여백 버퍼에 보관)
            if self._speech_buffer:
                self._preroll.extend(self._speech_buffer)
                self._speech_buffer.clear()
            self.is_speaking = False
            self._silence_samples = 0
            self._speech_samples = 0
            return None

        silence_chunks = self._silence_samples // self.chunk_samples
        excess = max(0, silence_chunks - self.pad_chunks)
        kept = self._speech_buffer[:-excess] if excess > 0 else self._speech_buffer
        audio = np.concatenate(kept, axis=0).astype(np.float32, copy=False)

        # Keep trailing silence frames in the pre-roll buffer for the next segment(후행 침묵 프레임을 다음 발화의 앞여백 버퍼에 보관)
        if silence_chunks > 0:
            self._preroll.extend(self._speech_buffer[-silence_chunks:])
        self._speech_buffer.clear()
        self.is_speaking = False
        self._silence_samples = 0
        self._speech_samples = 0
        self.segment_count += 1
        return audio

    def step(self, chunk: Union[np.ndarray, bytes, bytearray]) -> Optional[np.ndarray]:
        if chunk is None or len(chunk) == 0:
            return None

        if isinstance(chunk, (bytes, bytearray)):
            arr = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
        elif isinstance(chunk, np.ndarray):
            arr = chunk.mean(axis=1) if chunk.ndim > 1 else chunk
            if np.issubdtype(arr.dtype, np.integer):
                arr = (arr / 32768.0).astype(np.float32)
            else:
                # Reuse contiguous float32 arrays where possible(가능한 경우 연속된 float32 배열을 복사 없이 재사용)
                arr = np.ascontiguousarray(arr, dtype=np.float32)
        else:
            arr = np.array(chunk, dtype=np.float32)

        # Fast path: one full frame and no remainder(빠른 경로: 완전한 프레임 하나이며 잔여 버퍼가 없는 경우)
        n = self.chunk_samples
        if len(self._remainder) == 0 and len(arr) == n:
            return self._process_frame(arr)

        buf = np.concatenate([self._remainder, arr]) if len(self._remainder) > 0 else arr
        completed = []
        offset, total = 0, len(buf)
        while total - offset >= n:
            seg = self._process_frame(buf[offset : offset + n])
            if seg is not None:
                completed.append(seg)
            offset += n
        self._remainder = buf[offset:].copy() if offset < total else np.empty(0, dtype=np.float32)
        if not completed:
            return None
        return completed[0] if len(completed) == 1 else np.concatenate(completed, axis=0)

    def flush(self) -> Optional[np.ndarray]:
        return self._finalize() if self.is_speaking else None

    def close(self) -> None:
        self.reset()
