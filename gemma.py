"""gemma.py - Local in-process Gemma translation module for OMRID(OMRID용 로컬 인프로세스 Gemma 번역 모듈)

- Runs GGUF inference using llama-cpp-python without an HTTP server.(HTTP 서버 없이 llama-cpp-python으로 GGUF 모델 추론을 실행)
- Defaults: 4 CPU threads, context 256, batch 128, CPU inference and mmap.(기본값: CPU 스레드 4개, 컨텍스트 256, 배치 128, CPU 추론 및 mmap)
  Thread, context and batch defaults can be overridden by environment variables.(스레드, 컨텍스트, 배치 기본값은 환경변수로 변경 가능)
- Uses LanguageDisk instances to translate into one target language at a time.(LanguageDisk를 사용해 한 번에 하나의 목표 언어로 번역)
"""

from __future__ import annotations

import glob
import inspect
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Generator, List, Optional, Set

# Configure logging(로거 설정)
logger = logging.getLogger("OMRID.Gemma")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

__all__ = [
    "translate_text",
    "translate_to_english",
    "init_engine",
    "get_engine",
    "check_connection",
    "MultiTranslationManager",
    "LanguageDisk",
    "GemmaLocalEngine",
    "PRESET_DISKS",
    "COMMON_SYSTEM_PROMPT_PREFIX",
    "HAS_LLAMA_CPP_PYTHON",
]

# Load llama-cpp-python (pip install llama-cpp-python), (llama-cpp-python 패키지 로드)
def _ensure_windows_llama_dll_path() -> None:
    """Add candidate llama.cpp and OpenMP DLL paths on Windows.(Windows에서 llama.cpp 및 OpenMP DLL 후보 경로를 추가)"""
    if sys.platform != "win32":
        return
    try:
        import importlib.util
        spec = importlib.util.find_spec("llama_cpp")
        extra_dirs: List[str] = []
        if spec and spec.submodule_search_locations:
            lib_dir = os.path.join(list(spec.submodule_search_locations)[0], "lib")
            if os.path.isdir(lib_dir):
                extra_dirs.append(lib_dir)
        vcomp_candidates = [
            r"D:\vsc++\VC\Redist\MSVC\14.51.36231\x64\Microsoft.VC145.OpenMP",
            os.path.expanduser(r"~\.lmstudio\extensions\backends\llama.cpp-win-x86_64-avx2-2.67.0"),
        ]
        for d in vcomp_candidates:
            if os.path.isdir(d):
                extra_dirs.append(d)
        if extra_dirs:
            current_path = os.environ.get("PATH", "")
            missing = [d for d in extra_dirs if d.lower() not in current_path.lower()]
            if missing:
                os.environ["PATH"] = os.pathsep.join(missing) + os.pathsep + current_path
    except Exception:
        pass


_ensure_windows_llama_dll_path()

try:
    # Load the Llama engine and internal C API(Llama 엔진 및 내부 C API 로드)
    import llama_cpp
    from llama_cpp import Llama
    from llama_cpp import _internals as _llama_internals
    HAS_LLAMA_CPP_PYTHON = True
except (ImportError, Exception):
    HAS_LLAMA_CPP_PYTHON = False
    llama_cpp: Any = None
    Llama: Any = None
    _llama_internals: Any = None

# [Raspberry Pi default settings(라즈베리파이 기본 설정)]
# Default to 4 CPU threads; OMRID_LLAMA_THREADS can override this(기본 CPU 스레드 4개; 환경변수로 변경 가능)
# Default context: 256; batch: 128; environment variables can override both (기본 컨텍스트 256, 배치 128; 환경변수로 변경 가능)
DEFAULT_NUM_THREADS = int(os.environ.get("OMRID_LLAMA_THREADS", "4"))
DEFAULT_CTX_SIZE = int(os.environ.get("OMRID_LLAMA_CTX", "256"))
DEFAULT_BATCH_SIZE = int(os.environ.get("OMRID_LLAMA_BATCH", "128"))

# Map language codes to English names for prompts(프롬프트용 언어 코드와 영문 언어명 매핑)
LANGUAGE_ENGLISH_NAMES: Dict[str, str] = {
    "ko": "Korean",
    "en": "English",
    "ja": "Japanese",
    "zh": "Simplified Chinese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "el": "Greek",
    "nl": "Dutch",
    "pl": "Polish",
    "vi": "Vietnamese",
    "ar": "Arabic",
}

def find_gemma_model_path() -> Optional[str]:
    """Find a Gemma GGUF model using an environment variable and local paths.(환경변수와 로컬 경로에서 Gemma GGUF 모델을 탐색)"""
    # 1. Try the path specified in the environment variable(환경변수로 지정된 경로 우선)
    env_path = os.environ.get("OMRID_GEMMA_MODEL_PATH")
    if env_path and os.path.isfile(env_path):
        return os.path.abspath(env_path)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # 2. Search the project models directory for GGUF files(프로젝트 models 폴더에서 GGUF 탐색)
    project_models = glob.glob(os.path.join(base_dir, "models", "**", "*.gguf"), recursive=True)
    if project_models:
        return os.path.abspath(project_models[0])

    # 3.  Search the parent directory for GGUF files(프로젝트 상위 디렉터리에서 GGUF 탐색)
    parent_models = glob.glob(os.path.join(base_dir, "..", "*.gguf"))
    if parent_models:
        return os.path.abspath(parent_models[0])

    # 4. Check candidate paths on local drives and Raspberry Pi(로컬 드라이브 및 라즈베리파이 경로 확인)
    candidate_paths = [
        os.path.join(base_dir, "models", "gemma-4-E2B_q4_0-it.gguf"),
        os.path.join(base_dir, "..", "gemma-4-E2B_q4_0-it.gguf"),
        "/home/user/ssd/gemma-4-E2B_q4_0-it.gguf",
        "/home/user/Downloads/gemma-4-E2B-it-qat-q4_0-gguf/gemma-4-E2B_q4_0-it.gguf",
        r"H:\LMstudio\google\gemma-4-E2B-it-qat-q4_0-gguf\gemma-4-E2B_q4_0-it.gguf",
        r"G:\gemma-4-E2B-it-qat-q4_0-gguf\gemma-4-E2B_q4_0-it.gguf",
        r"G:\LLM_models\lmstudio-community\gemma-4-E2B-it-GGUF\gemma-4-E2B-it-Q4_K_M.gguf",
        os.path.expanduser("~/models/gemma-4-E2B_q4_0-it.gguf"),
        os.path.expanduser("~/ssd/gemma-4-E2B_q4_0-it.gguf"),
        "/home/pi/models/gemma-4-E2B_q4_0-it.gguf",
    ]
    for p in candidate_paths:
        if os.path.isfile(p):
            return os.path.abspath(p)

    return None


# Shared system prompt for LanguageDisk instances(LanguageDisk 공통 시스템 프롬프트)
COMMON_SYSTEM_PROMPT_PREFIX: str = (
    "You are a real-time translator. "
    "Do NOT think, deliberate, or reason. Never output <think> tags. "
    "Output ONLY the natural translation without preamble, notes, or explanations."
)

# 1. Local in-process Gemma engine (llama-cpp-python), (로컬 인프로세스 Gemma 추론 엔진)
class GemmaLocalEngine:
    """Load a GGUF model and run local in-process inference.(GGUF 모델을 불러와 로컬 프로세스에서 추론합니다.)
    - Supports greedy decoding and pre-warming a shared prefix in the KV cache.(Greedy 디코딩과 KV 캐시의 공통 프리픽스 사전 준비를 지원)
    - Reuses a cached translation-direction prefix when possible.(가능한 경우 캐시된 번역 방향 프리픽스를 재사용)
    - Truncates the cache after inference to retain an available prefix.(추론 후 사용 가능한 프리픽스만 남기도록 캐시를 정리)
    """
    _instance: Optional[GemmaLocalEngine] = None
    llm: Any = None

    def __init__(
        self,
        model_path: Optional[str] = None,
        n_threads: int = DEFAULT_NUM_THREADS,
        n_ctx: int = DEFAULT_CTX_SIZE,
        n_batch: int = DEFAULT_BATCH_SIZE,
    ):
        self.model_path = model_path or find_gemma_model_path()
        self.n_threads = n_threads
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.llm: Any = None
        self.is_loaded = False
        # Prompt KV cache state and metrics(프롬프트 KV 캐시 상태 및 지표)
        self._common_sys_tokens: List[int] = []
        self._univ_prefix_tokens: List[int] = []
        self.common_sys_token_count: int = 0
        self._turn_prefix: str = "<|turn>system\n"
        self._turn_suffix: str = "<turn|>\n"
        self._user_turn_prefix: str = "<|turn>user\n"
        self._model_turn_prefix: str = "<|turn>model\n"
        self._sys_turn_tokens_cache: Dict[str, List[int]] = {}
        self._dir_tokens_cache: Dict[str, List[int]] = {}
        self._supports_chat_template_kwargs: bool = False
        self._greedy_sampler: Any = None
        self._vocab: Any = None
        self._use_fast_batch: bool = False
        self._flash_attn_enabled: bool = False
        self._nl_token_ids: Set[int] = {107, 108}
        self.last_reused_tokens: int = 0
        self.total_reused_tokens: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def _init_common_system_tokens(self) -> None:
        """Initialize common prompt tokens and the greedy sampler, then pre-warm the KV cache.(공통 프롬프트 토큰과 Greedy 샘플러를 초기화하고 KV 캐시를 사전 준비합니다.)"""
        self._common_sys_tokens = []
        self._univ_prefix_tokens = []
        self.common_sys_token_count = 0
        self._sys_turn_tokens_cache.clear()
        self._dir_tokens_cache.clear()
        if self.llm is None:
            return
        try:
            import inspect
            engine: Any = self.llm
            try:
                sig = inspect.signature(engine.create_chat_completion)
                self._supports_chat_template_kwargs = "chat_template_kwargs" in sig.parameters
            except Exception:
                self._supports_chat_template_kwargs = False

            chat_template = ""
            if hasattr(engine, "metadata") and isinstance(engine.metadata, dict):
                chat_template = str(engine.metadata.get("tokenizer.chat_template", ""))
            if "<start_of_turn>" in chat_template and "<|turn>" not in chat_template:
                self._turn_prefix = "<start_of_turn>system\n"
                self._turn_suffix = "<end_of_turn>\n"
                self._user_turn_prefix = "<start_of_turn>user\n"
                self._model_turn_prefix = "<start_of_turn>model\n"
            else:
                self._turn_prefix = "<|turn>system\n"
                self._turn_suffix = "<turn|>\n"
                self._user_turn_prefix = "<|turn>user\n"
                self._model_turn_prefix = "<|turn>model\n"

            # Initialize a greedy sampler(Greedy 샘플러 초기화)
            if _llama_internals is not None and hasattr(_llama_internals, "LlamaSampler"):
                sampler = _llama_internals.LlamaSampler()
                sampler.add_greedy()
                self._greedy_sampler = sampler
            if hasattr(engine, "_model") and engine._model is not None:
                self._vocab = getattr(engine._model, "vocab", None)
            batch_obj = getattr(engine, "_batch", None)
            ctx_obj = getattr(engine, "_ctx", None)
            self._use_fast_batch = (
                batch_obj is not None
                and getattr(batch_obj, "batch", None) is not None
                and ctx_obj is not None
                and getattr(ctx_obj, "ctx", None) is not None
                and getattr(engine, "input_ids", None) is not None
                and hasattr(llama_cpp, "llama_decode")
            )

            nl_ids = {
                toks[0]
                for seq in (b"\n", b"\n\n")
                if len(toks := list(engine.tokenize(seq, add_bos=False, special=False))) == 1
            }
            if nl_ids:
                self._nl_token_ids = nl_ids

            # Compute system-turn and universal-prefix tokens(시스템 턴 및 공통 프리픽스 토큰 계산)
            sys_str = f"{self._turn_prefix}{COMMON_SYSTEM_PROMPT_PREFIX.strip()}{self._turn_suffix}"
            sys_tokens = list(engine.tokenize(sys_str.encode("utf-8"), add_bos=True, special=True))
            self._sys_turn_tokens_cache[COMMON_SYSTEM_PROMPT_PREFIX.strip()] = sys_tokens

            univ_str = f"{sys_str}{self._user_turn_prefix}[Translate "
            univ_tokens = list(engine.tokenize(univ_str.encode("utf-8"), add_bos=True, special=True))
            if univ_tokens:
                self._univ_prefix_tokens = univ_tokens
                self._common_sys_tokens = univ_tokens
                self.common_sys_token_count = len(univ_tokens)
                # Pre-warm the KV cache(KV 캐시 사전 준비)
                engine.reset()
                if hasattr(engine, "_ctx") and engine._ctx is not None and hasattr(engine._ctx, "kv_cache_clear"):
                    engine._ctx.kv_cache_clear()
                engine.eval(univ_tokens)
        except Exception as e:
            logger.warning(f"[Gemma] 공통 시스템 프롬프트 토큰 초기화 실패: {e}")

    def _get_dir_tokens(self, dir_header: str) -> List[int]:
        """Cache and return the complete translation-direction prefix token sequence.(번역 방향을 포함한 전체 프리픽스 토큰 시퀀스를 캐싱하여 반환)"""
        cached = self._dir_tokens_cache.get(dir_header)
        if cached is not None:
            return cached
        if self.llm is None or not self._univ_prefix_tokens:
            return []
        try:
            engine: Any = self.llm
            ext_tokens = list(engine.tokenize(dir_header.encode("utf-8"), add_bos=False, special=True))
            full_tokens = self._univ_prefix_tokens + ext_tokens
            self._dir_tokens_cache[dir_header] = full_tokens
            return full_tokens
        except Exception:
            return []

    def _get_sys_turn_tokens(self, system_prompt: str) -> List[int]:
        """Cache and return the system-turn token sequence for a system prompt.(시스템 프롬프트의 시스템 턴 토큰 시퀀스를 캐싱하여 반환)"""
        key = system_prompt.strip()
        cached = self._sys_turn_tokens_cache.get(key)
        if cached is not None:
            return cached
        if self.llm is None or not key:
            return []
        try:
            engine: Any = self.llm
            full_sys_str = f"{self._turn_prefix}{key}{self._turn_suffix}"
            tokens = list(engine.tokenize(full_sys_str.encode("utf-8"), add_bos=True, special=True))
            self._sys_turn_tokens_cache[key] = tokens
            return tokens
        except Exception:
            return []

    def reset_cache(self) -> None:
        """Reset the KV cache and input_ids buffer.(KV 캐시와 input_ids 버퍼를 초기화)"""
        if self.llm is None:
            return
        engine: Any = self.llm
        try:
            if hasattr(engine, "reset"):
                engine.reset()
            if hasattr(engine, "_ctx") and engine._ctx is not None:
                if hasattr(engine._ctx, "kv_cache_clear"):
                    engine._ctx.kv_cache_clear()
                elif hasattr(engine._ctx, "kv_cache_seq_rm"):
                    engine._ctx.kv_cache_seq_rm(-1, 0, -1)
            if hasattr(engine, "input_ids") and engine.input_ids is not None:
                engine.input_ids[:] = 0
        except Exception:
            pass

    def _truncate_kv_to_length(self, keep_len: int) -> int:
        """Truncate the KV cache and input_ids after the specified token position.(지정한 토큰 위치 이후의 KV 캐시와 input_ids를 자름)"""
        if self.llm is None or keep_len <= 0:
            self.reset_cache()
            return 0
        engine: Any = self.llm
        try:
            if getattr(engine, "n_tokens", 0) > keep_len:
                if hasattr(engine, "_ctx") and engine._ctx is not None:
                    engine._ctx.kv_cache_seq_rm(-1, keep_len, -1)
                engine.input_ids[keep_len:] = 0
                engine.n_tokens = keep_len
            return keep_len
        except Exception:
            self.reset_cache()
            return 0

    def _truncate_kv_to_common_prefix(self, system_prompt: str, keep_full_system: bool = False) -> int:
        """Retain a matching common prefix or reset the cache.(일치하는 공통 프리픽스만 남기거나 캐시를 초기화)"""
        if self.llm is None:
            return 0
        engine: Any = self.llm
        univ_len = len(self._univ_prefix_tokens)
        n_tok = getattr(engine, "n_tokens", 0)

        if (
            univ_len > 0
            and system_prompt.strip() == COMMON_SYSTEM_PROMPT_PREFIX.strip()
            and n_tok >= univ_len
            and hasattr(engine, "input_ids")
            and list(engine.input_ids[:univ_len]) == self._univ_prefix_tokens
        ):
            return self._truncate_kv_to_length(univ_len)

        sys_tokens = self._get_sys_turn_tokens(system_prompt)
        sys_len = len(sys_tokens)
        if (
            sys_len > 0
            and n_tok >= sys_len
            and hasattr(engine, "input_ids")
            and list(engine.input_ids[:sys_len]) == sys_tokens
        ):
            return self._truncate_kv_to_length(sys_len)

        self.reset_cache()
        return 0

    def load(self) -> bool:
        if self.is_loaded and self.llm is not None:
            return True

        if not HAS_LLAMA_CPP_PYTHON or Llama is None:
            logger.error("[Gemma] 'llama-cpp-python' 패키지가 설치되어 있지 않습니다. 터미널에서 'pip install llama-cpp-python'을 실행해주세요.")
            return False

        if not self.model_path or not os.path.isfile(self.model_path):
            logger.error(f"[Gemma] GGUF 모델 파일을 찾을 수 없습니다: {self.model_path}")
            return False

        try:
            logger.info(f"[Gemma] 라즈베리파이 로컬 CPU 추론 모델 로드 중: '{self.model_path}'")
            logger.info(f"[Gemma] 설정: threads={self.n_threads}, ctx={self.n_ctx}, batch={self.n_batch}")
            
            t0 = time.perf_counter()
            # Use Any for the constructor call(생성자 호출에 Any 타입 사용)
            llama_cls: Any = Llama
            llama_kwargs: Dict[str, Any] = {
                "model_path": self.model_path,
                "n_threads": self.n_threads,
                "n_ctx": self.n_ctx,
                "n_batch": self.n_batch,
                "n_gpu_layers": 0,      # CPU only(CPU 전용)
                "use_mmap": True,       # Use memory mapping(메모리 매핑 사용)
                "use_mlock": False,
                "verbose": False,
            }
            try:
                init_params = inspect.signature(llama_cls.__init__).parameters
                if "n_threads_batch" in init_params:
                    llama_kwargs["n_threads_batch"] = self.n_threads
                if "logits_all" in init_params:
                    llama_kwargs["logits_all"] = False
                if "flash_attn" in init_params:
                    llama_kwargs["flash_attn"] = True
            except Exception:
                pass

            try:
                self.llm = llama_cls(**llama_kwargs)
                self._flash_attn_enabled = bool(llama_kwargs.get("flash_attn", False))
            except Exception:
                if "flash_attn" in llama_kwargs:
                    llama_kwargs.pop("flash_attn", None)
                    self.llm = llama_cls(**llama_kwargs)
                    self._flash_attn_enabled = False
                else:
                    raise

            self._init_common_system_tokens()
            elapsed = time.perf_counter() - t0
            self.is_loaded = True
            logger.info(
                f"[Gemma] 로컬 모델 로드 및 KV 프리워밍 완료 (소요 시간: {elapsed:.2f}s, "
                f"상주 프리픽스 토큰: {self.common_sys_token_count}개, "
                f"flash_attn={self._flash_attn_enabled}, C-Batch={self._use_fast_batch})"
            )
            return True
        except Exception as e:
            logger.error(f"[Gemma] 모델 로드 실패: {e}")
            self.is_loaded = False
            return False

    def _generate_fast_greedy(
        self,
        user_prompt: str,
        max_tokens: int,
    ) -> Optional[str]:
        """Run the direct greedy decoding path.(Direct Greedy 디코딩 경로를 실행)"""
        engine: Any = self.llm
        univ_tokens = self._univ_prefix_tokens
        univ_len = len(univ_tokens)

        rest = user_prompt[len("[Translate "):]
        nl_idx = rest.find("\n")
        if nl_idx != -1:
            dir_header = rest[: nl_idx + 1]
            source_body = rest[nl_idx + 1 :]
        else:
            dir_header = ""
            source_body = rest

        dir_tokens = self._get_dir_tokens(dir_header) if dir_header else univ_tokens
        dir_len = len(dir_tokens)

        body_str = f"{source_body}{self._turn_suffix}{self._model_turn_prefix}"
        body_tokens = list(engine.tokenize(body_str.encode("utf-8"), add_bos=False, special=True))
        prompt_tokens = dir_tokens + body_tokens

        n_tok = getattr(engine, "n_tokens", 0)
        if n_tok >= dir_len and list(engine.input_ids[:dir_len]) == dir_tokens:
            # Reuse the cached prefix for the same translation direction(동일 번역 방향의 캐시된 프리픽스 재사용)
            self._truncate_kv_to_length(dir_len)
            to_eval = body_tokens
            reused = dir_len
        elif n_tok >= univ_len and list(engine.input_ids[:univ_len]) == univ_tokens:
            # Reuse the universal prefix when the direction changes(번역 방향이 바뀌면 공통 프리픽스 재사용)
            self._truncate_kv_to_length(univ_len)
            to_eval = prompt_tokens[univ_len:]
            reused = univ_len
        else:
            self.reset_cache()
            to_eval = prompt_tokens
            reused = 0

        self.last_reused_tokens = reused
        if reused > 0:
            self.cache_hits += 1
            self.total_reused_tokens += reused
        else:
            self.cache_misses += 1

        gen_tokens: List[int] = []
        has_content = False
        leading_nl = 0
        sampler = self._greedy_sampler
        vocab = self._vocab
        nl_ids = self._nl_token_ids
        ctx = getattr(engine, "_ctx", None)
        batch = getattr(engine, "_batch", None)
        c_ctx = getattr(ctx, "ctx", None)
        c_batch = getattr(batch, "batch", None)
        use_fast = self._use_fast_batch and (c_ctx is not None) and (c_batch is not None)

        try:
            if to_eval:
                engine.eval(to_eval)
            cur_pos = int(getattr(engine, "n_tokens", len(prompt_tokens)))
            safe_limit = min(max_tokens, max(0, self.n_ctx - cur_pos))

            if use_fast:
                c_batch.n_tokens = 1
                c_batch.seq_id[0][0] = 0
                c_batch.n_seq_id[0] = 1
                c_batch.logits[0] = True

            for step_idx in range(safe_limit):
                tok = sampler.sample(ctx, -1)
                if llama_cpp.llama_vocab_is_eog(vocab, tok):
                    break
                if tok in nl_ids:
                    if has_content:
                        break
                    leading_nl += 1
                    if leading_nl > 2:
                        break
                else:
                    has_content = True
                    gen_tokens.append(tok)
                if step_idx + 1 >= safe_limit:
                    break

                if use_fast:
                    try:
                        c_batch.token[0] = tok
                        c_batch.pos[0] = cur_pos
                        if llama_cpp.llama_decode(c_ctx, c_batch) != 0:
                            raise RuntimeError("C-Batch llama_decode failed")
                        engine.input_ids[cur_pos] = tok
                        cur_pos += 1
                        engine.n_tokens = cur_pos
                        continue
                    except Exception:
                        use_fast = False

                engine.eval([tok])
                cur_pos += 1
        finally:
            # Remove source and generated tokens from the KV cache after inference(추론 후 원문과 생성 토큰을 KV 캐시에서 제거)
            # Keep an available prefix for the next request(다음 요청을 위해 사용 가능한 프리픽스 유지)
            if getattr(engine, "n_tokens", 0) >= dir_len:
                self._truncate_kv_to_length(dir_len)
            elif getattr(engine, "n_tokens", 0) >= univ_len:
                self._truncate_kv_to_length(univ_len)
            else:
                self.reset_cache()

        if not gen_tokens:
            return None

        raw_bytes = engine.detokenize(gen_tokens, prev_tokens=prompt_tokens, special=False)
        return raw_bytes.decode("utf-8", errors="replace").strip()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> Optional[str]:
        if not self.is_loaded or self.llm is None:
            if not self.load() or self.llm is None:
                return None

        try:
            # Use direct greedy decoding for supported translation requests(지원되는 번역 요청에 Direct Greedy 디코딩 사용)
            if (
                temperature <= 0.0
                and self._greedy_sampler is not None
                and self._vocab is not None
                and self._univ_prefix_tokens
                and system_prompt.strip() == COMMON_SYSTEM_PROMPT_PREFIX.strip()
                and user_prompt.startswith("[Translate ")
            ):
                return self._generate_fast_greedy(user_prompt=user_prompt, max_tokens=max_tokens)

            # Use the compatible path for custom prompts or nonzero temperature(사용자 지정 프롬프트 또는 0이 아닌 temperature용 호환 경로)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

            engine: Any = self.llm
            reused = self._truncate_kv_to_common_prefix(system_prompt, keep_full_system=True)
            self.last_reused_tokens = reused
            if reused > 0:
                self.cache_hits += 1
                self.total_reused_tokens += reused
            else:
                self.cache_misses += 1

            chat_kwargs: Dict[str, Any] = {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "repeat_penalty": 1.0,
                "stop": [
                    "<turn|>",
                    "<|turn>",
                    "<end_of_turn>",
                    "<start_of_turn>",
                    "</think>",
                    "\n\n",
                    "\nSource:",
                    "\nTarget:",
                    "\nOriginal:",
                ],
            }
            if self._supports_chat_template_kwargs:
                chat_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

            try:
                response = engine.create_chat_completion(**chat_kwargs)
            finally:
                self._truncate_kv_to_common_prefix(system_prompt, keep_full_system=True)

            choices = response.get("choices", [])
            if not choices:
                return None

            content = choices[0].get("message", {}).get("content", "")
            return content.strip()
        except Exception as e:
            logger.error(f"[Gemma] 추론 실행 오류: {e}")
            self.reset_cache()
            return None


_global_engine: Optional[GemmaLocalEngine] = None

def get_engine() -> GemmaLocalEngine:
    global _global_engine
    if _global_engine is None:
        _global_engine = GemmaLocalEngine()
    return _global_engine

def init_engine(model_path: Optional[str] = None) -> bool:
    """Load the Gemma model when called.(호출 시 Gemma 모델을 불러옴)"""
    engine = get_engine()
    if model_path:
        engine.model_path = model_path
    return engine.load()

def check_connection() -> bool:
    """Check whether llama-cpp-python is available and a model path exists.(llama-cpp-python 사용 가능 여부와 모델 경로의 존재를 확인)"""
    return HAS_LLAMA_CPP_PYTHON and (find_gemma_model_path() is not None)


# 2. LanguageDisk (language cartridge / 언어 카트리지 규격)
@dataclass(slots=True)
class LanguageDisk:
    """Data class for a single target-language cartridge.(단일 목표 언어 카트리지를 나타내는 데이터 클래스)"""
    lang_code: str
    lang_name: str
    priority: int = 10
    custom_system_prompt: Optional[str] = None
    target_name_en: str = field(default="")

    def __post_init__(self) -> None:
        self.lang_code = self.lang_code.strip().lower()
        if not self.target_name_en:
            self.target_name_en = LANGUAGE_ENGLISH_NAMES.get(
                self.lang_code, self.lang_name
            )

    def get_system_prompt(self) -> str:
        if self.custom_system_prompt:
            return f"{COMMON_SYSTEM_PROMPT_PREFIX} {self.custom_system_prompt.strip()}"
        return COMMON_SYSTEM_PROMPT_PREFIX

    def build_user_prompt(self, source_text: str, source_lang: str = "auto") -> str:
        src_label = LANGUAGE_ENGLISH_NAMES.get(
            (source_lang or "").lower(), source_lang or "Original"
        )
        return f"[Translate {src_label} -> {self.target_name_en}]\n{source_text.strip()}"


# 3. Preset language disks (PRESET_DISKS) / 사전 정의 언어 디스크
# Preset disks share COMMON_SYSTEM_PROMPT_PREFIX(기본 디스크는 공통 시스템 프롬프트를 공유)
# The shared prefix may be reused when cache conditions are met(캐시 조건이 맞으면 공통 프리픽스 재사용 가능)
DISK_KO = LanguageDisk(lang_code="ko", lang_name="한국어", priority=1)
DISK_EN = LanguageDisk(lang_code="en", lang_name="영어", priority=2)
DISK_JA = LanguageDisk(lang_code="ja", lang_name="일본어", priority=3)
DISK_ZH = LanguageDisk(lang_code="zh", lang_name="중국어", priority=4)
DISK_ES = LanguageDisk(lang_code="es", lang_name="스페인어", priority=5)
DISK_FR = LanguageDisk(lang_code="fr", lang_name="프랑스어", priority=6)
DISK_DE = LanguageDisk(lang_code="de", lang_name="독일어", priority=7)
DISK_IT = LanguageDisk(lang_code="it", lang_name="이탈리아어", priority=8)
DISK_PT = LanguageDisk(lang_code="pt", lang_name="포르투갈어", priority=9)
DISK_EL = LanguageDisk(lang_code="el", lang_name="그리스어", priority=10)
DISK_NL = LanguageDisk(lang_code="nl", lang_name="네덜란드어", priority=11)
DISK_PL = LanguageDisk(lang_code="pl", lang_name="폴란드어", priority=12)
DISK_VI = LanguageDisk(lang_code="vi", lang_name="베트남어", priority=13)
DISK_AR = LanguageDisk(lang_code="ar", lang_name="아랍어", priority=14)

PRESET_DISKS: Dict[str, LanguageDisk] = {
    disk.lang_code: disk
    for disk in (
        DISK_KO, DISK_EN, DISK_JA, DISK_ZH, DISK_ES, DISK_FR, DISK_DE,
        DISK_IT, DISK_PT, DISK_EL, DISK_NL, DISK_PL, DISK_VI, DISK_AR,
    )
}


# 4. MultiTranslationManager: one-to-one translation(1:1 번역 관리자)
class MultiTranslationManager:
    """Manage translations using the local GemmaLocalEngine.(로컬 GemmaLocalEngine을 사용하여 번역을 관리)"""
    _PREAMBLE_PATTERN = re.compile(
        r"^(?:"
        r"here(?:'s| is) the (?:[a-z\s-]+ )?translation\s*[:\-]\s*|"
        r"translated text\s*[:\-]\s*|"
        r"[a-z\s()-]+ translation\s*[:\-]\s*|"
        r"translation\s*[:\-]\s*|"
        r"번역(?:\s*결과)?\s*[:\-]\s*|"
        r"翻訳(?:\s*結果)?\s*[:\-：]\s*|"
        r"翻译(?:\s*结果)?\s*[:\-：]\s*"
        r")",
        re.IGNORECASE,
    )
    _THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
    _CODE_FENCE_PATTERN = re.compile(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", re.MULTILINE)

    def __init__(
        self,
        engine: Optional[GemmaLocalEngine] = None,
        max_tokens: int = 128,  # Default maximum output tokens(기본 최대 출력 토큰 수)
        temperature: float = 0.0,
        skip_same_language: bool = True,
        **kwargs  # Ignore legacy arguments such as base_url(base_url 등 이전 호환 인자 무시)
    ):
        self.engine = engine or get_engine()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.skip_same_language = skip_same_language
        self._slots: Dict[str, LanguageDisk] = {}

    def check_connection(self) -> bool:
        return self.engine.is_loaded or check_connection()

    @classmethod
    def _clean_translation(cls, raw_text: str) -> str:
        """Clean preambles, thinking tags, code fences, and surrounding quotes from output.(출력에서 서두, 생각 태그, 코드 펜스 및 양끝의 따옴표를 정리)"""
        if not raw_text:
            return ""

        cleaned = cls._THINK_TAG_PATTERN.sub("", raw_text).strip()
        cleaned = cls._CODE_FENCE_PATTERN.sub("", cleaned).strip()
        cleaned = cls._PREAMBLE_PATTERN.sub("", cleaned).strip()

        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        if len(lines) > 1:
            filtered_lines = []
            for line in lines:
                low = line.lower()
                if low.startswith(("note:", "explanation:", "literal translation:", "* ", "- ")):
                    continue
                # Stop at a subsequent language label(다음 언어 라벨이 나오면 이전 번역까지만 사용)
                if re.match(r"^[A-Z][a-z]+(\s+[A-Za-z]+)?\s*[:：]", line):
                    if filtered_lines:
                        break
                    line = re.sub(r"^[A-Z][a-z]+(\s+[A-Za-z]+)?\s*[:：]\s*", "", line).strip()
                line = cls._PREAMBLE_PATTERN.sub("", line).strip()
                if line:
                    filtered_lines.append(line)
            if filtered_lines:
                cleaned = " ".join(filtered_lines)

        quote_pairs = [('"', '"'), ("'", "'"), ("\u201c", "\u201d"), ("「", "」")]
        for open_q, close_q in quote_pairs:
            if cleaned.startswith(open_q) and cleaned.endswith(close_q) and len(cleaned) >= 2:
                cleaned = cleaned[len(open_q) : -len(close_q)].strip()

        return cleaned

    def _translate_single_disk(
        self, disk: LanguageDisk, source_text: str, source_lang: str
    ) -> Optional[Dict[str, object]]:
        """
        단일 LanguageDisk에 대해 로컬 Gemma 추론을 수행합니다.
        """
        norm_source_lang = (source_lang or "auto").strip().lower()

        # Pass through when source and target languages match(원문과 목표 언어가 같으면 그대로 반환)
        if self.skip_same_language and norm_source_lang == disk.lang_code:
            return {
                "lang_code": disk.lang_code,
                "lang_name": disk.lang_name,
                "translated_text": source_text.strip(),
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        raw_text = self.engine.generate(
            system_prompt=disk.get_system_prompt(),
            user_prompt=disk.build_user_prompt(source_text, norm_source_lang),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if not raw_text:
            return None

        cleaned_text = self._clean_translation(raw_text)
        return {
            "lang_code": disk.lang_code,
            "lang_name": disk.lang_name,
            "translated_text": cleaned_text,
            "latency_ms": latency_ms,
        }

    def translate(
        self, text: str, source_lang: str = "auto", target_disks: Optional[List[LanguageDisk]] = None
    ) -> Generator[Dict[str, object], None, None]:
        """Translate sequentially for the specified disks and yield each result.(지정된 디스크에 대해 순차적으로 번역하고 결과를 차례로 반환)"""
        disks = target_disks or list(self._slots.values())
        for disk in disks:
            res = self._translate_single_disk(disk, text, source_lang)
            if res:
                yield res

    def translate_pair(self, text: str, target_lang: str, source_lang: str = "auto") -> Optional[str]:
        """Translate text into one target language.(원문을 하나의 목표 언어로 번역)"""
        target_code = (target_lang or "").strip().lower()
        disk = PRESET_DISKS.get(target_code)
        if disk is None:
            disk = LanguageDisk(
                lang_code=target_code,
                lang_name=LANGUAGE_ENGLISH_NAMES.get(target_code, target_code.upper())
            )
        res = self._translate_single_disk(disk, text, source_lang)
        return str(res["translated_text"]) if res and "translated_text" in res else None


# Convenience functions(간편 편의 함수)
_global_manager: Optional[MultiTranslationManager] = None

def get_manager() -> MultiTranslationManager:
    global _global_manager
    if _global_manager is None:
        _global_manager = MultiTranslationManager()
    return _global_manager

def translate_text(text: str, target_lang: str, source_lang: str = "auto") -> Optional[str]:
    """Translate text into one target language using the local Gemma engine.(로컬 Gemma 엔진으로 원문을 하나의 목표 언어로 번역)"""
    return get_manager().translate_pair(text, target_lang=target_lang, source_lang=source_lang)

def translate_to_english(text: str, source_language: str = "ko") -> Optional[str]:
    """Convenience function for translation into English.(영어 번역을 위한 편의 함수)"""
    return translate_text(text, target_lang="en", source_lang=source_language)

