"""supertonic_tts.py - On-device speech synthesis using Supertonic 3(Supertonic 3 기반 온디바이스 음성 합성 모듈)

- Provides language tags for Korean, English, and Japanese.(한국어, 영어, 일본어 언어 태그를 제공)
- Supports M4 (male) and F4 (female) voice styles.(M4(남성), F4(여성) 음성을 지원)
- Uses 5 synthesis steps by default; the setting can be changed.(기본 합성 단계는 5이며, 설정을 변경 가능)
- Resamples audio when needed and caches the selected output device.(필요할 때 오디오를 리샘플링하고 선택한 출력 장치를 저장)
- Uses local model files when available and attempts a download if they are missing.(로컬 모델 파일을 사용하며 파일이 없으면 다운로드를 시도)
"""

import json
import logging
import os
import queue
import re
import threading
import time
import urllib.request
from math import gcd
from typing import Optional, Tuple
from unicodedata import normalize

import numpy as np
import onnxruntime as ort
import sounddevice as sd

try:
    from scipy.signal import resample_poly as _scipy_resample_poly
except ImportError:
    _scipy_resample_poly = None

logger = logging.getLogger("OMRID.TTS")

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "supertonic-3")
VOICE_STYLES = {"M4": "남성 (M4)", "F4": "여성 (F4)"}
HF_URLS = [
    "https://huggingface.co/Supertone/supertonic-3/resolve/main",
    "https://huggingface.co/supertone-oss-archive/supertonic-3/resolve/main",
]
REQUIRED_FILES = [
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "voice_styles/M4.json",
    "voice_styles/F4.json",
]

DEFAULT_TTS_THREADS = min(os.cpu_count() or 4, 4)
DEFAULT_TTS_VOLUME = float(os.environ.get("OMRID_TTS_VOLUME", "0.6"))
DEFAULT_TTS_STEPS = int(os.environ.get("OMRID_TTS_STEPS", "5"))
DEFAULT_TTS_SPEED = float(os.environ.get("OMRID_TTS_SPEED", "1.05"))


def _ensure_file(rel_path: str) -> str:
    local_path = os.path.join(MODEL_DIR, *rel_path.split("/"))
    if os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
        return local_path

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp_path = local_path + ".part"
    downloaded = False
    logger.info(f"[Supertonic] 로컬에 모델 파일이 없어 다운로드를 시도합니다: {rel_path}")
    for base in HF_URLS:
        url = f"{base}/{rel_path}"
        try:
            urllib.request.urlretrieve(url, tmp_path)
            os.replace(tmp_path, local_path)
            downloaded = True
            break
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            logger.debug(f"[Supertonic] 다운로드 재시도 ({e})")

    if not downloaded:
        raise FileNotFoundError(
            f"[Supertonic] 모델 파일이 없고 인터넷 다운로드에 실패했습니다: {local_path}"
        )
    return local_path


def _mask(lens: np.ndarray) -> np.ndarray:
    return (np.arange(int(lens.max())) < lens[:, None]).astype(np.float32)[:, None, :]


def _split_into_sentences(text: str) -> list[str]:
    clean = text.strip()
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？\n])\s+", clean) if p.strip()]
    return parts if parts else [clean]


def _get_output_device() -> Optional[int]:
    env_dev = os.environ.get("OMRID_OUTPUT_DEVICE")
    if env_dev is not None and env_dev.strip():
        try:
            return int(env_dev)
        except ValueError:
            return None

    try:
        sd.check_output_settings(device=None)
        return None
    except Exception:
        pass

    try:
        def_dev = sd.default.device
        out_dev = def_dev[1] if isinstance(def_dev, (list, tuple)) else def_dev
        if out_dev is not None and out_dev >= 0:
            return int(out_dev)
    except Exception:
        pass

    try:
        devices = sd.query_devices()
        for idx, dev in enumerate(devices):
            if dev.get("max_output_channels", 0) > 0:
                return idx
    except Exception as e:
        logger.warning(f"[Supertonic] 오디오 장치 목록 조회 중 오류: {e}")

    return None


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
   """Resample audio using SciPy polyphase resampling when available.(SciPy를 사용할 수 있으면 Polyphase 방식으로 리샘플링)
    Fall back to linear interpolation when SciPy is unavailable.(SciPy를 사용할 수 없으면 선형 보간을 사용)"""
    if orig_sr == target_sr or len(audio) == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)

    if _scipy_resample_poly is not None:
        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        resampled = _scipy_resample_poly(audio, up, down)
        return np.ascontiguousarray(resampled, dtype=np.float32)

    num_target_samples = int(round(len(audio) * float(target_sr) / float(orig_sr)))
    x_orig = np.linspace(0, 1, len(audio), endpoint=False, dtype=np.float32)
    x_target = np.linspace(0, 1, num_target_samples, endpoint=False, dtype=np.float32)
    return np.ascontiguousarray(np.interp(x_target, x_orig, audio), dtype=np.float32)


def _get_supported_samplerate(device: Optional[int], desired_sr: int = 44100) -> int:
    try:
        sd.check_output_settings(device=device, samplerate=desired_sr)
        return desired_sr
    except Exception:
        pass

    for candidate_sr in (48000, 32000, 24000, 16000):
        try:
            sd.check_output_settings(device=device, samplerate=candidate_sr)
            logger.info(f"[Supertonic] 스피커 샘플레이트 자동 변환 적용: {desired_sr}Hz -> {candidate_sr}Hz")
            return candidate_sr
        except Exception:
            continue

    try:
        dev_info = sd.query_devices(device, "output")
        return int(dev_info.get("default_samplerate", 48000))
    except Exception:
        return 48000


def _prepare_playback_audio(audio: np.ndarray, orig_sr: int, target_sr: int, volume: float) -> np.ndarray:
    """Resample if needed, apply volume scaling, and clip the audio.(필요 시 리샘플링한 뒤 볼륨을 조절하고 오디오를 클리핑)"""    
    wav = _resample_audio(audio, orig_sr, target_sr) if target_sr != orig_sr else audio
    wav = np.clip(wav * volume, -0.98, 0.98)
    return np.ascontiguousarray(wav, dtype=np.float32)


class SupertonicTTSEngine:
    """Supertonic 3 ONNX inference engine.(Supertonic 3 ONNX 추론 엔진)"""

    def __init__(self, num_threads: Optional[int] = None):
        for rel in REQUIRED_FILES:
            _ensure_file(rel)

        onnx_dir = os.path.join(MODEL_DIR, "onnx")
        cfg_path = os.path.join(onnx_dir, "tts.json")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.sr = int(cfg["ae"]["sample_rate"])
        self.chunk = int(cfg["ae"]["base_chunk_size"]) * int(cfg["ttl"]["chunk_compress_factor"])
        self.ldim = int(cfg["ttl"]["latent_dim"]) * int(cfg["ttl"]["chunk_compress_factor"])

        with open(os.path.join(onnx_dir, "unicode_indexer.json"), "r", encoding="utf-8") as f:
            self.indexer = json.load(f)

        self.num_threads = num_threads if num_threads is not None else DEFAULT_TTS_THREADS
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass
        providers = ["CPUExecutionProvider"]

        self.dp = ort.InferenceSession(os.path.join(onnx_dir, "duration_predictor.onnx"), opts, providers)
        self.enc = ort.InferenceSession(os.path.join(onnx_dir, "text_encoder.onnx"), opts, providers)
        self.est = ort.InferenceSession(os.path.join(onnx_dir, "vector_estimator.onnx"), opts, providers)
        self.voc = ort.InferenceSession(os.path.join(onnx_dir, "vocoder.onnx"), opts, providers)

        self.styles = {}
        for v in ("M4", "F4"):
            self.get_style(v)

        self.out_device: Optional[int] = None
        self.target_sr: int = self.sr
        self.refresh_output_device()

    def refresh_output_device(self) -> Tuple[Optional[int], int]:
        self.out_device = _get_output_device()
        self.target_sr = _get_supported_samplerate(self.out_device, desired_sr=self.sr)
        logger.info(
            f"[Supertonic] 출력 장치 캐싱 완료 "
            f"(device={self.out_device}, model_sr={self.sr}Hz -> target_sr={self.target_sr}Hz, "
            f"scipy_poly={_scipy_resample_poly is not None})"
        )
        return self.out_device, self.target_sr

    def get_style(self, voice: str) -> Tuple[np.ndarray, np.ndarray]:
        if voice not in self.styles:
            style_rel = f"voice_styles/{voice}.json"
            style_path = _ensure_file(style_rel)
            with open(style_path, "r", encoding="utf-8") as f:
                st = json.load(f)
            ttl = np.array(st["style_ttl"]["data"], np.float32).reshape(1, *st["style_ttl"]["dims"][1:])
            dp = np.array(st["style_dp"]["data"], np.float32).reshape(1, *st["style_dp"]["dims"][1:])
            self.styles[voice] = (ttl, dp)
        return self.styles[voice]

    def synthesize(
        self,
        text: str,
        lang: str = "ko",
        voice: str = "M4",
        steps: int = DEFAULT_TTS_STEPS,
        speed: float = DEFAULT_TTS_SPEED,
    ) -> Tuple[np.ndarray, float]:
        ttl, dp_style = self.get_style(voice)
        t = re.sub(r"\s+", " ", normalize("NFKD", text)).strip()
        if not re.search(r"[.!?;:,'\"')\]}…。」』】〉》›»]$", t):
            t += "."

        lang_tag = lang if lang in ("ko", "en", "ja") else "na"
        tagged = f"<{lang_tag}>{t}</{lang_tag}>"
        idx_len = len(self.indexer)
        ids = np.array([[self.indexer[ord(c)] if ord(c) < idx_len else 0 for c in tagged]], dtype=np.int64)
        t_mask = _mask(np.array([ids.shape[1]], dtype=np.int64))

        dur = self.dp.run(None, {"text_ids": ids, "style_dp": dp_style, "text_mask": t_mask})[0] / speed
        emb = self.enc.run(None, {"text_ids": ids, "style_ttl": ttl, "text_mask": t_mask})[0]

        wav_len = (dur * self.sr).astype(np.int64)
        l_mask = _mask((wav_len + self.chunk - 1) // self.chunk)
        xt = np.random.randn(1, self.ldim, l_mask.shape[-1]).astype(np.float32) * l_mask

        total = np.array([steps], dtype=np.float32)
        for s in range(steps):
            xt = self.est.run(None, {
                "noisy_latent": xt, "text_emb": emb, "style_ttl": ttl, "text_mask": t_mask,
                "latent_mask": l_mask, "current_step": np.array([s], np.float32), "total_step": total,
            })[0]

        wav = self.voc.run(None, {"latent": xt})[0]
        sec = float(dur[0].item())
        trimmed = wav[0, : int(self.sr * sec)]
        return trimmed, sec


_engine: Optional[SupertonicTTSEngine] = None


def init_tts(num_threads: Optional[int] = None) -> bool:
    global _engine
    if _engine is None:
        try:
            _engine = SupertonicTTSEngine(num_threads=num_threads)
            logger.info(
                f"[Supertonic] TTS 엔진 초기화 완료 "
                f"(threads={_engine.num_threads}, vol={DEFAULT_TTS_VOLUME}, steps={DEFAULT_TTS_STEPS})"
            )
            return True
        except Exception as e:
            logger.error(f"[Supertonic] TTS 엔진 초기화 실패: {e}")
            return False
    return True


def speak(
    text: str,
    lang: str = "ko",
    voice: str = "M4",
    steps: Optional[int] = None,
    speed: Optional[float] = None,
    volume: Optional[float] = None,
) -> bool:
    global _engine
    clean_text = (text or "").strip()
    if not clean_text:
        return False

    if _engine is None:
        if not init_tts():
            return False

    use_steps = DEFAULT_TTS_STEPS if steps is None else int(steps)
    use_speed = DEFAULT_TTS_SPEED if speed is None else float(speed)
    vol = DEFAULT_TTS_VOLUME if volume is None else max(0.0, min(1.0, float(volume)))

    try:
        out_device = _engine.out_device
        target_sr = _engine.target_sr
        chunks = _split_into_sentences(clean_text)

        if len(chunks) == 1:
            t0 = time.perf_counter()
            audio, dur = _engine.synthesize(chunks[0], lang=lang, voice=voice, steps=use_steps, speed=use_speed)
            scaled_audio = _prepare_playback_audio(audio, _engine.sr, target_sr, vol)
            synth_ms = (time.perf_counter() - t0) * 1000.0
            peak = float(np.max(np.abs(scaled_audio))) if len(scaled_audio) else 0.0
            logger.info(f"[Supertonic] 합성 완료 ({synth_ms:.1f}ms, audio={dur:.2f}s, sr={target_sr}Hz, peak={peak:.2f})")
            try:
                sd.play(scaled_audio, samplerate=target_sr, device=out_device)
                sd.wait()
            except Exception as play_err:
                logger.warning(f"[Supertonic] 기본 재생 실패 ({play_err}), 48000Hz 폴백 시도")
                fb_audio = _prepare_playback_audio(audio, _engine.sr, 48000, vol)
                sd.play(fb_audio, samplerate=48000, device=out_device)
                sd.wait()
            return True

        audio_q: queue.Queue[Optional[Tuple[np.ndarray, int]]] = queue.Queue(maxsize=4)

        def _audio_player():
            while True:
                item = audio_q.get()
                if item is None:
                    break
                wav_data, rate = item
                try:
                    sd.play(wav_data, samplerate=rate, device=out_device)
                    sd.wait()
                except Exception as play_err:
                    logger.warning(f"[Supertonic] 스트리밍 재생 실패 ({play_err}), 48000Hz 폴백 재생")
                    fb_audio = _resample_audio(wav_data, rate, 48000)
                    sd.play(fb_audio, samplerate=48000, device=out_device)
                    sd.wait()
                time.sleep(0.04)

        player_thread = threading.Thread(target=_audio_player, daemon=True)
        player_thread.start()

        for idx, chunk in enumerate(chunks):
            t0 = time.perf_counter()
            chunk_audio, dur = _engine.synthesize(chunk, lang=lang, voice=voice, steps=use_steps, speed=use_speed)
            scaled_chunk = _prepare_playback_audio(chunk_audio, _engine.sr, target_sr, vol)
            if idx == 0:
                synth_ms = (time.perf_counter() - t0) * 1000.0
                peak = float(np.max(np.abs(scaled_chunk))) if len(scaled_chunk) else 0.0
                logger.info(f"[Supertonic] 첫 문장 합성 완료 ({synth_ms:.1f}ms, audio={dur:.2f}s, sr={target_sr}Hz, peak={peak:.2f})")
            audio_q.put((scaled_chunk, target_sr))

        audio_q.put(None)
        player_thread.join()
        return True

    except Exception as e:
        logger.error(f"[Supertonic] 음성 재생 실패: {e}")
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("[테스트] supertonic_tts.py 단독 실행 검증...")
    init_tts(num_threads=4)
    speak("안녕하세요, 반갑습니다.", lang="ko", voice="M4")
    speak("Hello, nice to meet you.", lang="en", voice="F4")
    print("[테스트] 완료!")
