"""
transcribe_nano.py - Multilingual speech recognition with Cohere Transcribe 2.0 Nano(Cohere Transcribe 2.0 Nano 기반 다국어 음성 인식 모듈)

[Features / 특징]
- Uses CohereLabs/cohere-transcribe-2.0-nano (450M, 14 supported languages).(CohereLabs/cohere-transcribe-2.0-nano 모델을 사용(450M, 14개 언어 지원))
- Supports local model files for offline use; otherwise resolves the model ID.(오프라인 사용을 위한 로컬 모델 파일을 지원하며, 없으면 모델 ID를 사용)
- Defaults to automatic language detection and clean transcription mode.（기본적으로 자동 언어 감지와 clean 전사 모드를 사용）
  The transcription mode can be changed via an environment variable.（전사 모드는 환경변수로 변경 가능）
- Provides interfaces used by the OMRID pipeline(OMRID 파이프라인에서 사용하는 인터페이스를 제공):
  init_asr, transcribe, transcribe_audio, detect_language_from_text, resolve_spoken_language.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any, Optional

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

logger = logging.getLogger("OMRID.TranscribeNano")

# 14 supported language codes(지원 언어 코드 14개)
SUPPORTED_LANG_CODES: tuple[str, ...] = (
    "ko", "en", "ja", "zh", "es", "fr", "de",
    "it", "pt", "el", "nl", "pl", "vi", "ar",
)

DEFAULT_MODEL_ID = os.environ.get("OMRID_STT_MODEL_ID", "CohereLabs/cohere-transcribe-2.0-nano")
DEFAULT_THREADS = int(os.environ.get("OMRID_ASR_THREADS", "4"))
DEFAULT_TRANSCRIPT_MODE = os.environ.get("OMRID_STT_MODE", "clean")       # "clean" 또는 "verbatim"
DEFAULT_QUANTIZE_MODE = os.environ.get("OMRID_STT_QUANTIZE", "bf16")      # "int8", "bf16", "none"
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("OMRID_STT_MAX_TOKENS", "128"))

# Unicode script patterns for language identification(언어 판별용 유니코드 문자 패턴)
SCRIPT_PATTERNS = {
    "ko": re.compile(r"[\uac00-\ud7a3\u1100-\u11ff]"),   # Hangul(한글)
    "ja": re.compile(r"[\u3040-\u309f\u30a0-\u30ff]"),   # Japanese kana(일본어 가나)
    "zh": re.compile(r"[\u4e00-\u9fff]"),                # Han characters(한자)
    "el": re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]"),   # Greek script(그리스 문자)
    "ar": re.compile(r"[\u0600-\u06ff]"),                # Arabic script(아랍 문자)
    "latin": re.compile(r"[a-zA-Z]"),                    # Latin alphabet(라틴 알파벳)
}

LATIN_LANGS = {"en", "es", "fr", "de", "it", "pt", "nl", "pl", "vi"}

# Character hints for Latin-script languages (higher weight) / 라틴 문자 기반 언어 구분용 고유 문자 (가중치 높음)
_LATIN_CHAR_HINTS = {
    "vi": re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.IGNORECASE),
    "pl": re.compile(r"[ąćęłńóśźż]", re.IGNORECASE),
    "de": re.compile(r"[ßäöü]", re.IGNORECASE),
    "es": re.compile(r"[ñ¿¡]", re.IGNORECASE),
    "fr": re.compile(r"[çœæàâèéêëîïôùûüÿ]", re.IGNORECASE),
    "pt": re.compile(r"[ãõçáâàéêíóôú]", re.IGNORECASE),
    "it": re.compile(r"[àèéìòóù]", re.IGNORECASE),
    "nl": re.compile(r"\b(?:ij|het|een|van|niet|maar)\b", re.IGNORECASE),
}

# Frequent function words for Latin-script languages(라틴 문자 기반 언어 구분용 고빈도 기능어)
_LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "is", "are", "you", "and", "to", "of", "in", "it", "that", "this", "for", "with", "have", "not", "hello", "thank"},
    "es": {"el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "por", "para", "con", "es", "hola", "gracias", "como"},
    "fr": {"le", "la", "les", "de", "des", "un", "une", "et", "est", "que", "dans", "pour", "pas", "vous", "bonjour", "merci", "je"},
    "de": {"der", "die", "das", "und", "ist", "ich", "nicht", "sie", "ein", "eine", "mit", "zu", "auf", "hallo", "danke", "wie"},
    "it": {"il", "lo", "la", "di", "che", "e", "un", "una", "per", "con", "non", "sono", "ciao", "grazie", "come", "questo"},
    "pt": {"o", "a", "os", "as", "de", "do", "da", "que", "e", "um", "uma", "para", "com", "nao", "não", "ola", "olá", "obrigado"},
    "nl": {"de", "het", "een", "van", "en", "in", "is", "ik", "niet", "dat", "op", "te", "met", "voor", "hallo", "bedankt"},
    "pl": {"i", "w", "na", "z", "do", "nie", "to", "jest", "sie", "się", "ze", "że", "jak", "co", "czesc", "cześć", "dziekuje", "dziękuję"},
    "vi": {"la", "là", "cua", "của", "va", "và", "khong", "không", "toi", "tôi", "ban", "bạn", "xin", "chao", "chào", "cam", "cảm", "on", "ơn"},
}

_MEANINGFUL_CHAR_PATTERN = re.compile(r"[^\W_]", re.UNICODE)
_NOISE_FILLER_TOKENS = {
    "음", "어", "아", "으", "흠", "하", "허", "후", "오", "우",
    "uh", "um", "hm", "hmm", "eh", "ah", "oh", "mm", "mhm",
}

# Global model state(전역 모델 상태)
_processor: Any = None
_model: Any = None
_device: torch.device = torch.device("cpu")
_model_dtype: torch.dtype = torch.float32


def _resolve_model_source(model_dir: Optional[str] = None) -> tuple[str, bool]:
    """Prefer a local model directory when available; otherwise return the model ID.(사용 가능한 로컬 모델 폴더를 우선하고, 없으면 모델 ID를 반환)"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []

    if model_dir:
        candidates.append(model_dir)
    env_dir = os.environ.get("OMRID_STT_MODEL_DIR") or os.environ.get("OMRID_MODEL_DIR")
    if env_dir:
        candidates.append(env_dir)

    candidates.extend([
        os.path.join(base_dir, "models", "cohere-transcribe-2.0-nano"),
        os.path.join(base_dir, "models", "transcribe-2.0-nano"),
        os.path.join(base_dir, "..", "models", "cohere-transcribe-2.0-nano"),
    ])

    for cand in candidates:
        abs_cand = os.path.abspath(cand)
        if os.path.isdir(abs_cand) and os.path.isfile(os.path.join(abs_cand, "config.json")):
            return abs_cand, True

    return DEFAULT_MODEL_ID, False


def init_asr(
    model_dir: Optional[str] = None,
    num_threads: int = DEFAULT_THREADS,
    provider: str = "cpu",
    language: Optional[str] = None,
) -> Any:
    """Initialize the Cohere Transcribe 2.0 Nano model and processor.(Cohere Transcribe 2.0 Nano 모델과 프로세서를 초기화)"""
    global _processor, _model, _device, _model_dtype

    if _model is not None and _processor is not None:
        return _model

    t0 = time.perf_counter()
    torch.set_num_threads(max(1, int(num_threads)))

    use_cuda = (provider == "cuda") or (provider == "auto" and torch.cuda.is_available())
    _device = torch.device("cuda" if use_cuda else "cpu")

    source, is_local = _resolve_model_source(model_dir)
    print(f"[ASR] Cohere Transcribe 2.0 Nano 로드 중... ({source}, local={is_local})")

    _processor = AutoProcessor.from_pretrained(source, local_files_only=is_local)

    load_dtype = torch.bfloat16 if (use_cuda or DEFAULT_QUANTIZE_MODE == "bf16") else torch.float32
    _model = AutoModelForSpeechSeq2Seq.from_pretrained(
        source,
        dtype=load_dtype,
        low_cpu_mem_usage=True,
        local_files_only=is_local,
    )
    _model.to(_device)
    _model.eval()
    if getattr(_model, "generation_config", None) is not None:
        _model.generation_config.max_length = None
    _model_dtype = load_dtype

    # Attempt dynamic INT8 quantization to reduce CPU memory use(CPU 메모리 절감을 위한 동적 INT8 양자화 시도)
    applied_quant = "none"
    if not use_cuda and DEFAULT_QUANTIZE_MODE == "int8":
        try:
            engines = getattr(torch.backends.quantized, "supported_engines", [])
            if "qnnpack" in engines:
                torch.backends.quantized.engine = "qnnpack"
            elif "fbgemm" in engines:
                torch.backends.quantized.engine = "fbgemm"

            _model = torch.ao.quantization.quantize_dynamic(
                _model, {torch.nn.Linear}, dtype=torch.qint8
            )
            _model_dtype = torch.float32
            applied_quant = f"int8({torch.backends.quantized.engine})"
        except Exception as q_err:
            logger.warning(f"[ASR] 동적 INT8 양자화 건너뜀 (fp32 유지): {q_err}")

    elapsed = time.perf_counter() - t0
    print(
        f"[ASR] Cohere Transcribe 2.0 Nano 초기화 완료! "
        f"({elapsed:.2f}s, device={_device}, quant={applied_quant}, threads={num_threads})"
    )
    return _model


def detect_language_from_text(text: str) -> Optional[str]:
    """Detect a character script in the text.(텍스트에서 문자 스크립트를 감지)"""
    if not text:
        return None
    for code in ("ko", "ja", "zh", "el", "ar"):
        if SCRIPT_PATTERNS[code].search(text):
            return code
    if SCRIPT_PATTERNS["latin"].search(text):
        return "latin"
    return None


def _score_latin_candidate(text: str, lang_code: str) -> float:
    """Score a Latin-script language candidate using character and word hints.(고유 문자와 단어를 이용해 라틴 문자 기반 후보 언어의 점수를 계산)"""
    score = 0.0
    hint_pat = _LATIN_CHAR_HINTS.get(lang_code)
    if hint_pat:
        score += len(hint_pat.findall(text)) * 2.5

    words = re.findall(r"[a-zA-ZÀ-ỹ]+", text.lower())
    sw = _LATIN_STOPWORDS.get(lang_code, set())
    for w in words:
        if w in sw:
            score += 1.5
    return score


def match_text_to_candidate_langs(text: str, candidate_langs: tuple[str, ...]) -> Optional[str]:
    """Match the transcript to one of the selected candidate languages.(전사 텍스트를 선택된 후보 언어 중 하나에 매칭)"""
    if not text:
        return None

    c_list = [c.lower().strip() for c in candidate_langs]
    c_set = set(c_list)

    has_ko = bool(SCRIPT_PATTERNS["ko"].search(text))
    if has_ko and "ko" in c_set:
        return "ko"

    has_ja = bool(SCRIPT_PATTERNS["ja"].search(text))
    if has_ja and "ja" in c_set:
        return "ja"

    has_hanzi = bool(SCRIPT_PATTERNS["zh"].search(text)) and not has_ja and not has_ko
    if has_hanzi:
        if "ja" in c_set and "zh" not in c_set:
            return "ja"
        if "zh" in c_set:
            return "zh"

    if "el" in c_set and SCRIPT_PATTERNS["el"].search(text):
        return "el"

    if "ar" in c_set and SCRIPT_PATTERNS["ar"].search(text):
        return "ar"

    if SCRIPT_PATTERNS["latin"].search(text):
        latin_candidates = [c for c in c_list if c in LATIN_LANGS]
        if len(latin_candidates) == 1:
            return latin_candidates[0]
        if len(latin_candidates) >= 2:
            scored = [( _score_latin_candidate(text, c), idx, c ) for idx, c in enumerate(latin_candidates)]
            # Prefer the first candidate when scores are tied(동점 시 첫 번째 후보 우선)
            scored.sort(key=lambda x: (-x[0], x[1]))
            return scored[0][2]

    return None


def resolve_spoken_language(
    raw_detected_lang: str,
    text: str,
    candidate_langs: tuple[str, ...] = ("ko", "en"),
) -> str:
    """Resolve the spoken language among the selected candidates.(선택된 후보 언어 중 최종 발화 언어를 결정)"""
    c_list = [c.lower().strip() for c in candidate_langs if c]
    if not c_list:
        c_list = ["ko", "en"]
    c_set = set(c_list)
    raw = (raw_detected_lang or "").strip().lower()

    matched = match_text_to_candidate_langs(text, tuple(c_list))
    if matched and matched in c_set:
        return matched

    if raw in c_set:
        return raw

    return c_list[0]


def _is_valid_speech_for_candidates(text: str, candidate_langs: tuple[str, ...]) -> bool:
    """Filter text using candidate scripts, length, and filler-token checks.(후보 언어의 문자, 텍스트 길이 및 추임새 토큰을 기준으로 텍스트를 걸러냄)"""
    if not text:
        return False

    allowed = {c.lower().strip() for c in candidate_langs}

    if "ko" not in allowed and SCRIPT_PATTERNS["ko"].search(text):
        return False
    if "ja" not in allowed and SCRIPT_PATTERNS["ja"].search(text):
        return False
    if "zh" not in allowed and "ja" not in allowed and SCRIPT_PATTERNS["zh"].search(text):
        return False
    if "el" not in allowed and SCRIPT_PATTERNS["el"].search(text):
        return False
    if "ar" not in allowed and SCRIPT_PATTERNS["ar"].search(text):
        return False

    if match_text_to_candidate_langs(text, candidate_langs) is None:
        return False

    pure_chars = "".join(_MEANINGFUL_CHAR_PATTERN.findall(text))
    if not pure_chars or len(pure_chars) <= 1:
        return False
    if pure_chars.lower() in _NOISE_FILLER_TOKENS:
        return False

    return True


def transcribe(
    audio: np.ndarray,
    candidate_langs: tuple[str, ...] = ("ko", "en"),
    sample_rate: int = 16000,
    forced_language: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Transcribe audio and return (recognized text, resolved language code).(오디오를 전사하고 (인식 텍스트, 판별 언어 코드)를 반환)
    The default sample rate is 16 kHz. Return None when no valid speech is found.(기본 샘플링 주파수는 16 kHz이며, 유효한 음성이 없으면 None을 반환)."""
    if _model is None or _processor is None:
        init_asr()

    if audio is None or len(audio) == 0:
        return None

    duration = len(audio) / sample_rate
    if duration < 0.25:
        return None

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if np.issubdtype(audio.dtype, np.integer):
        audio_data = np.ascontiguousarray((audio / 32768.0).reshape(-1), dtype=np.float32)
    elif audio.dtype == np.float32 and audio.ndim == 1 and audio.flags.c_contiguous:
        audio_data = audio
    else:
        audio_data = np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)

    # Skip very low-amplitude audio (RMS < 0.001)(극저진폭 무음 차단)
    if float(np.dot(audio_data, audio_data)) < len(audio_data) * 1e-6:
        return None

    valid_candidates = tuple(
        c.lower().strip() for c in candidate_langs if c and c.lower().strip() in SUPPORTED_LANG_CODES
    )
    if not valid_candidates:
        valid_candidates = ("ko", "en")

    # Use a supported forced language; otherwise use automatic detection(지원되는 강제 언어를 사용하고, 없으면 자동 감지)
    req_lang = forced_language if forced_language in SUPPORTED_LANG_CODES else None

    try:
        t0 = time.perf_counter()
        inputs = _processor.apply_transcription_request(
            audio_data,
            language=req_lang,
            transcript_mode=DEFAULT_TRANSCRIPT_MODE,
        )
        chunk_index = inputs.get("audio_chunk_index", None)
        inputs = inputs.to(_device, dtype=_model_dtype)

        with torch.inference_mode():
            outputs = _model.generate(
                **inputs,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
            )

        decode_kwargs: dict[str, Any] = {"skip_special_tokens": True}
        if chunk_index is not None:
            decode_kwargs["audio_chunk_index"] = chunk_index

        decoded = _processor.decode(outputs, **decode_kwargs)
        raw_text = decoded[0] if isinstance(decoded, list) else str(decoded)
        text = re.sub(r"\s+", " ", raw_text).strip()
        stt_ms = (time.perf_counter() - t0) * 1000.0

        if not text:
            return None

        if not _is_valid_speech_for_candidates(text, valid_candidates):
            logger.info(f"[ASR] 후보 언어 외/노이즈 스킵 ({stt_ms:.1f}ms): '{text}'")
            return None

        final_lang = resolve_spoken_language(req_lang or "", text, valid_candidates)
        logger.info(f"[ASR] Transcribe 2.0 Nano 완료 ({stt_ms:.1f}ms, {duration:.2f}s audio) [{final_lang}]: {text}")
        return (text, final_lang)

    except Exception as e:
        logger.error(f"[ASR Error] 음성 인식 처리 중 오류: {e}", exc_info=True)
        return None


def transcribe_audio(
    audio_data: np.ndarray,
    sample_rate: int = 16000,
    language: Optional[str] = None,
) -> Optional[dict]:
    """Return a dictionary for compatibility with the existing OMRID interface.(기존 OMRID 인터페이스와의 호환을 위해 딕셔너리를 반환)"""
    candidate = (language, "en") if language else ("ko", "en")
    res = transcribe(
        audio_data,
        candidate_langs=candidate,
        sample_rate=sample_rate,
        forced_language=language,
    )
    if not res:
        return None
    text, lang = res
    return {
        "text": text,
        "language": lang,
        "language_probability": 1.0,
    }
