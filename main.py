"""
main.py - Main controller and entry point for the OMRID offline consecutive interpretation system
          OMRID 오프라인 순차 통역 장치의 메인 컨트롤러 및 실행 진입점

[Architecture / 구성]
- User interface / 사용자 인터페이스: gui.py
- Voice activity detection / 음성 구간 감지: Silero_VAD.py
- Speech recognition / 음성 인식: transcribe_nano.py(Cohere Transcribe 2.0 Nano)
- Translation / 번역: gemma.py(Gemma 4 GGUF)
- Speech synthesis / 음성 합성: supertonic_tts.py(Supertonic 3)
"""

import logging
import os
import queue
import re
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

# 프로젝트 루트 경로 등록
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import gemma as _gemma
gemma: Any = _gemma

import gui
from Silero_VAD import SileroVADDetector
import transcribe_nano as stt
import supertonic_tts

# 로깅 설정
logger = logging.getLogger("OMRID.Main")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter("[%(asctime)s][%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


class OMRIDController:
    """Controller for the OMRID offline consecutive interpretation pipeline.(OMRID 실시간 오프라인 통역 파이프라인 제어기)"""

    def __init__(self, start_gui: bool = True, preload_models: bool = True):
        self.lang1: str = "ko"
        self.lang2: str = "en"
        self.lang3: Optional[str] = None
        self.mode_name: str = "KO⇄EN"
        self.candidate_langs: tuple[str, ...] = ("ko", "en")
        self.current_voice: str = "M4"
        self.is_mic_active: bool = False
        self.is_running: bool = True
        self.models_loaded: bool = False

        # State variables for half-duplex audio feedback prevention(반이중 오디오 피드백 방지를 위한 상태 변수)
        self.is_speaker_playing: bool = False
        self.echo_cooldown_until: float = 0.0
        self.tts_lock = threading.Lock()

        # Audio and VAD settings(오디오 및 VAD 설정)
        self.sample_rate: int = 16000
        self.chunk_size: int = 512
        self.audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=256)
        self.vad = SileroVADDetector(
            sample_rate=self.sample_rate,
            threshold=float(os.environ.get("OMRID_VAD_THRESHOLD", "0.50")),
            min_silence_duration_ms=int(os.environ.get("OMRID_MIN_SILENCE_MS", "350")),
            speech_pad_ms=int(os.environ.get("OMRID_SPEECH_PAD_MS", "300")),
            min_speech_ms=int(os.environ.get("OMRID_MIN_SPEECH_MS", "300")),
            min_rms=float(os.environ.get("OMRID_VAD_MIN_RMS", "0.005")),
        )

        self.stream: Any = None

        # 1. Load models synchronously before starting the GUI(모델 선행 동기 로딩)
        if preload_models:
            self._load_models_sync()

        # 2. Create the GUI(GUI 생성)
        self.gui: Optional[gui.OMRIDGui] = None
        if start_gui:
            self.gui = gui.OMRIDGui(
                on_languages_selected=self.on_languages_selected,
                on_mic_toggle=self.on_mic_toggle,
                on_manual_test_input=self.on_manual_test_input,
                on_voice_toggle=self.on_voice_toggle,
                on_close=self.on_close,
                initial_voice=self.current_voice,
            )
            self.gui.set_status("준비 완료 (대기)")

        # 3. Start the pipeline worker thread(파이프라인 워커 스레드 시작)
        self.worker_thread = threading.Thread(target=self._pipeline_worker, daemon=True)
        self.worker_thread.start()

    def _load_models_sync(self):
        """Load Gemma 4, Cohere Transcribe 2.0 Nano, and Supertonic 3 into memory before displaying the GUI. (GUI 표시 전 Gemma 4, Cohere Transcribe 2.0 Nano, Supertonic 3를 메모리에 로드)"""

        print("[1/3] Loading local translation model (Gemma 4 GGUF)...") # 로컬 번역 모델(Gemma 4 GGUF) 로딩
        try:
            if not gemma.init_engine():
                logger.warning("[OMRID] Gemma model initialization warning (check paths and packages)") # Gemma 모델 경로 및 패키지 확인 필요 알림
        except Exception as e:
            logger.warning(f"[OMRID] Error loading Gemma: {e}") # Gemma 모델 로드 중 오류 발생 알림

        print("[2/3] Loading speech recognition model (Cohere Transcribe 2.0 Nano)...") # 음성 인식 모델(Cohere Transcribe 2.0 Nano) 로딩
        try:
            stt.init_asr()
        except Exception as e:
            logger.warning(f"[OMRID] Error loading Transcribe 2.0 Nano: {e}") # Transcribe 2.0 Nano 로드 중 오류 발생 알림

        print("[3/3] Loading offline TTS engine (Supertonic 3)...") # 오프라인 TTS 엔진(Supertonic 3) 로딩
        try:
            supertonic_tts.init_tts(num_threads=4)
        except Exception as e:
            logger.warning(f"[OMRID] Error loading Supertonic TTS: {e}") # Supertonic TTS 로드 중 오류 발생 알림

        self.models_loaded = True
        print("[OMRID] Model initialization process finished.\n") # 모델 초기화 과정 종료 알림

    def _clear_audio_queue(self):
        with self.audio_queue.mutex:
            self.audio_queue.queue.clear()

    # Event handlers (View -> Controller), (이벤트 핸들러)
    def on_languages_selected(
        self,
        lang1: str,
        lang2: str,
        mode_name: str = "",
        lang3: Optional[str] = None,
    ):
        self.lang1 = lang1
        self.lang2 = lang2
        self.lang3 = lang3
        if lang3:
            self.mode_name = mode_name or f"{lang1.upper()}⇄{lang2.upper()}⇄{lang3.upper()}"
            self.candidate_langs = (lang1, lang2, lang3)
            lang_desc = f"{lang1.upper()} ⇄ {lang2.upper()} ⇄ {lang3.upper()}"
        else:
            self.mode_name = mode_name or f"{lang1.upper()}⇄{lang2.upper()}"
            self.candidate_langs = (lang1, lang2)
            lang_desc = f"{lang1.upper()} ⇄ {lang2.upper()}"

        logger.info(
            f"[OMRID] 통역 언어 설정: [{self.mode_name}] "
            f"({lang_desc}) | 음성: {self.current_voice}"
        )
        if self.gui and not self.is_mic_active:
            self.gui.set_status(f"[{self.mode_name}] 마이크 꺼짐 (대기)")

    def on_voice_toggle(self, voice: str):
        self.current_voice = voice
        logger.info(f"[OMRID] TTS 음성 설정 변경: {voice}")

    def on_mic_toggle(self, requested_state: bool):
        if requested_state:
            self._start_microphone()
        else:
            self._stop_microphone()

    def _start_microphone(self):
        if self.is_mic_active:
            return

        try:
            import sounddevice as sd
            self.vad.reset()
            self._clear_audio_queue()

            def _audio_callback(indata, frames, time_info, status):
                if status:
                    logger.debug(f"[Audio] 스트림 상태: {status}")

                now = time.time()
                if self.is_speaker_playing or (now < self.echo_cooldown_until):
                    return

                if self.is_mic_active:
                    chunk = indata[:, 0].copy()
                    try:
                        self.audio_queue.put_nowait(chunk)
                    except queue.Full:
                        try:
                            self.audio_queue.get_nowait()
                            self.audio_queue.put_nowait(chunk)
                        except (queue.Empty, queue.Full):
                            pass

            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                callback=_audio_callback,
            )
            self.stream.start()
            self.is_mic_active = True
            if self.gui:
                self.gui.set_mic_state(True)
                self.gui.set_status("🎙️ 마이크 켜짐 (듣는 중...)")
            logger.info("[OMRID] 마이크 녹음 시작")
        except Exception as e:
            logger.error(f"[OMRID] 마이크 시작 실패: {e}")
            self.is_mic_active = False
            if self.gui:
                self.gui.set_mic_state(False)
                self.gui.set_status("⚠️ 마이크 장치 오류 (연결 확인)")

    def _stop_microphone(self):
        self.is_mic_active = False
        if self.stream is not None:
            try:
                stream: Any = self.stream
                if hasattr(stream, "stop"):
                    stream.stop()
                if hasattr(stream, "close"):
                    stream.close()
            except Exception as e:
                logger.debug(f"[OMRID] 스트림 닫기 예외: {e}")
            self.stream = None

        self.vad.reset()
        self._clear_audio_queue()

        if self.gui:
            self.gui.set_mic_state(False)
            self.gui.set_status("마이크 꺼짐 (대기)")
        logger.info("[OMRID] 마이크 녹음 중단")

    def _speak_half_duplex(self, text: str, lang: str, voice: Optional[str] = None) -> bool:
        """Half-Duplex(반이중) 안전 음성 재생 및 0.30초 잔향 쿨다운"""
        clean = (text or "").strip()
        if not clean:
            return False

        use_voice = voice or self.current_voice
        with self.tts_lock:
            self.is_speaker_playing = True
            try:
                success = supertonic_tts.speak(clean, lang=lang, voice=use_voice)
            finally:
                self.echo_cooldown_until = time.time() + 0.30
                self._clear_audio_queue()
                self.vad.reset()
                self.is_speaker_playing = False
        return success

    def _translate_and_present(self, original_text: str, detected_lang: str):
        """번역 -> GUI 표시 -> Supertonic 3 Half-Duplex 음성 출력 (2언어 / 3언어 지원)"""
        target_langs = [lang for lang in self.candidate_langs if lang != detected_lang]
        if not target_langs:
            target_langs = [self.lang2 if detected_lang == self.lang1 else self.lang1]

        translations: dict[str, str] = {}
        for target_lang in target_langs:
            if self.gui:
                self.gui.set_status(f"번역 중 ({detected_lang.upper()} ➔ {target_lang.upper()})...")

            logger.info(f"[LLM] 번역 요청 ({detected_lang} -> {target_lang}): {original_text}")
            t0 = time.perf_counter()
            translated_text = gemma.translate_text(
                original_text,
                target_lang=target_lang,
                source_lang=detected_lang,
            )
            llm_ms = (time.perf_counter() - t0) * 1000.0
            final_translated = (translated_text or original_text).strip()
            logger.info(f"[LLM] 번역 완료 ({llm_ms:.1f}ms) [{target_lang.upper()}]: {final_translated}")
            translations[target_lang] = final_translated

        # Display translations before playing them through the speaker (번역 결과를 화면에 표시한 뒤 스피커로 출력)
        if self.gui:
            if len(target_langs) == 1:
                only_target = target_langs[0]
                self.gui.display_speech_result(
                    speaker_lang=detected_lang,
                    original_text=original_text,
                    target_lang=only_target,
                    translated_text=translations[only_target],
                )
            else:
                self.gui.display_multi_speech_result(
                    speaker_lang=detected_lang,
                    original_text=original_text,
                    translations=translations,
                )

        for target_lang in target_langs:
            if self.gui:
                self.gui.set_status(f"🔊 음성 출력 중 ({target_lang.upper()})...")
            self._speak_half_duplex(translations[target_lang], target_lang, voice=self.current_voice)

    def on_manual_test_input(self, text: str):
        """Ctrl+T 수동 발화 테스트"""
        if not text:
            return

        def _test_worker():
            logger.info(f"[TestInput] 수동 발화 입력: {text}")
            try:
                detected = stt.resolve_spoken_language("", text, self.candidate_langs)
                self._translate_and_present(text, detected)
                self._restore_mic_status()
            except Exception as e:
                logger.error(f"[TestInput] 번역 실패: {e}")
                if self.gui:
                    self.gui.set_status("⚠️ 번역 실패")

        threading.Thread(target=_test_worker, daemon=True).start()

    def on_close(self):
        logger.info("[OMRID] 프로그램 종료 처리 중...")
        self.is_running = False
        self._stop_microphone()
        self.audio_queue.put(None)

    # VAD -> STT -> LLM -> TTS worker(TTS 워커)
    def _pipeline_worker(self):
        while self.is_running:
            chunk = self.audio_queue.get()
            if chunk is None:
                break

            if not self.is_mic_active:
                continue

            speech_audio = self.vad.step(chunk)
            if speech_audio is not None:
                self._process_speech_segment(speech_audio)

    def _process_speech_segment(self, audio: np.ndarray):
        if self.is_speaker_playing or (time.time() < self.echo_cooldown_until):
            logger.debug("[Pipeline] TTS 스피커 재생/잔향 중 수음된 세그먼트 폐기")
            return

        dur_sec = len(audio) / self.sample_rate
        if dur_sec < 0.30:
            return

        logger.info(f"[Pipeline] 발화 감지 ({dur_sec:.2f}초), Transcribe 2.0 Nano 음성 인식 시작...")
        if self.gui:
            self.gui.set_status("음성 인식 중...")

        try:
            res = stt.transcribe(
                audio,
                candidate_langs=self.candidate_langs,
                sample_rate=self.sample_rate,
            )
            if not res:
                logger.info("[Pipeline] 전사된 텍스트 없음 (무음 또는 판별 불가)")
                return

            original_text, detected_lang = res[0].strip(), res[1]
            if not original_text:
                return

            meaningful_chars = re.sub(r"[\W_]+", "", original_text)
            if len(meaningful_chars) <= 1:
                logger.info(f"[Pipeline] 무의미한 1글자 단문/노이즈 스킵 ('{original_text}')")
                return

            logger.info(f"[STT] 인식 결과 [{detected_lang.upper()}]: {original_text}")
            self._translate_and_present(original_text, detected_lang)
        except Exception as e:
            logger.error(f"[Pipeline] 음성 처리 중 예외 발생: {e}", exc_info=True)
        finally:
            self._restore_mic_status()

    def _restore_mic_status(self):
        if self.gui:
            if self.is_mic_active:
                self.gui.set_status("🎙️ 마이크 켜짐 (듣는 중...)")
            else:
                self.gui.set_status("마이크 꺼짐 (대기)")

    def start(self):
        if self.gui:
            self.gui.mainloop()


def main():
    print("=" * 60)
    print(" [OMRID] Starting offline consecutive AI interpretation system...") # 실시간 오프라인 AI 통역기 구동 중...
    print(" - Display: 320x480 Raspberry Pi touch display") # 해상도: 320x480 라즈베리파이 터치 디스플레이
    print(" - Speech recognition: Cohere Transcribe 2.0 Nano (14 languages)") # 음성 인식: Cohere Transcribe 2.0 Nano (14개 언어)
    print(" - Translation engine: Gemma 4 GGUF (4 threads, in-process)") # 번역 엔진: Gemma 4 GGUF (4 스레드, 프로세스 내)
    print(" - Speech synthesis: Supertonic 3 (offline TTS, 4 threads)") # 음성 합성: Supertonic 3 (오프라인 TTS, 4 스레드)
    print("=" * 60)

    controller = OMRIDController(start_gui=True)
    controller.start()


if __name__ == "__main__":
    main()