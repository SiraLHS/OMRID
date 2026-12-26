"""
gui.py - Tkinter GUI for the OMRID 320x480 touch display(OMRID 320x480 터치 디스플레이용 Tkinter GUI)

[Design / 설계]
- Handles the user interface and sends user events to the controller.(사용자 인터페이스를 담당하고 입력 이벤트를 컨트롤러로 전달)
- Schedules UI updates from background workers using Tkinter's after().(백그라운드 워커의 UI 갱신은 Tkinter의 after()를 통해 예약)
- Language settings: select 2 or 3 languages and an M4/F4 voice.(언어 설정: 2개 또는 3개 언어와 M4/F4 음성을 선택)
- Interpretation screen: display speech and translations, and control the microphone.(통역 화면: 인식문과 번역문을 표시하고 마이크를 제어)
"""

import inspect
import sys
import tkinter as tk
from tkinter import ttk, simpledialog
from typing import Callable, Optional


# Font compatibility utility by OS(Windows / Raspberry Pi Linux) | (OS별 폰트 호환성 유틸리티) 
def get_font_family() -> str:
    if sys.platform.startswith("win"):
        return "Malgun Gothic"
    elif sys.platform.startswith("linux"):
        return "Noto Sans CJK KR"
    elif sys.platform.startswith("darwin"):
        return "Apple SD Gothic Neo"
    return "sans-serif"


FONT_MAIN = get_font_family()

SUPPORTED_LANGUAGES = [
    {"code": "ko", "name": "한국어", "full": "한국어 (Korean)"},
    {"code": "en", "name": "English", "full": "English (영어)"},
    {"code": "ja", "name": "日本語", "full": "日本語 (일본어)"},
    {"code": "zh", "name": "中文", "full": "中文 (중국어)"},
    {"code": "es", "name": "Español", "full": "Español (스페인어)"},
    {"code": "fr", "name": "Français", "full": "Français (프랑스어)"},
    {"code": "de", "name": "Deutsch", "full": "Deutsch (독일어)"},
    {"code": "it", "name": "Italiano", "full": "Italiano (이탈리아어)"},
    {"code": "pt", "name": "Português", "full": "Português (포르투갈어)"},
    {"code": "el", "name": "Ελληνικά", "full": "Ελληνικά (그리스어)"},
    {"code": "nl", "name": "Nederlands", "full": "Nederlands (네덜란드어)"},
    {"code": "pl", "name": "Polski", "full": "Polski (폴란드어)"},
    {"code": "vi", "name": "Tiếng Việt", "full": "Tiếng Việt (베트남어)"},
    {"code": "ar", "name": "العربية", "full": "العربية (아랍어)"},
]

LANG_CODE_TO_INFO = {item["code"]: item for item in SUPPORTED_LANGUAGES}
LANG_FULL_TO_CODE = {item["full"]: item["code"] for item in SUPPORTED_LANGUAGES}


class OMRIDGui(tk.Tk):
    """Main OMRID 320x480 GUI window(OMRID 320x480 메인 GUI 윈도우)"""

    def __init__(
        self,
        on_languages_selected: Optional[Callable[[str, str, str], None]] = None,
        on_mic_toggle: Optional[Callable[[bool], None]] = None,
        on_manual_test_input: Optional[Callable[[str], None]] = None,
        on_voice_toggle: Optional[Callable[[str], None]] = None,
        on_close: Optional[Callable[[], None]] = None,
        fullscreen: bool = True,
        initial_voice: str = "M4",
    ):
        super().__init__()

        # Register callbacks(콜백 등록)
        self._on_languages_selected = on_languages_selected
        self._on_mic_toggle = on_mic_toggle
        self._on_manual_test_input = on_manual_test_input
        self._on_voice_toggle = on_voice_toggle
        self._on_close = on_close
        self.selected_voice = initial_voice

        # Fix the window size at 320x480 and center it(320 x 480 해상도 고정 및 화면 중앙 배치)
        self.resizable(False, False)
        self.title("OMRID")
        self._set_geometry_centered(320, 480)

        # Bring the window to the front and set focus(화면 최상단으로 가져오기 및 포커스)
        self.lift()
        self.attributes("-topmost", True)
        self.after(200, lambda: self.attributes("-topmost", False))
        self.focus_force()

        # Dark theme palette optimized for touchscreens(터치스크린 최적화 다크 테마 팔레트)
        self.colors = {
            "bg": "#181825",            # Background(전체 배경)
            "panel_bg": "#1e1e2e",      # Card and text box background(카드 및 텍스트박스 배경)
            "header_bg": "#11111b",     # Header toolbar background(상단 헤더 툴바 배경)
            "fg": "#cdd6f4",            # Main text color(메인 글자색)
            "sub_fg": "#a6adc8",        # Secondary label color(서브 라벨 글자색)
            "accent_l1": "#89b4fa",     # Language 1 accent (sky blue) / 언어 1 테마색
            "accent_l2": "#a6e3a1",     # Language 2 accent (pastel green) / 언어 2 테마색
            "accent_l3": "#fab387",     # Language 3 accent (pastel peach) / 언어 3 테마색
            "accent_mode3": "#cba6f7",  # 3-language mode accent (purple) / 3언어 모드 버튼 강조색
            "btn_green": "#10b981",     # Microphone on button(마이크 켜기 버튼)
            "btn_red": "#ef4444",       # Microphone off button(마이크 끄기 버튼)
            "btn_blue": "#3b82f6",      # Main action button(메인 액션 버튼 (통역 시작))
            "border": "#313244",        # Border color(경계선 색상)
        }
        self.configure(bg=self.colors["bg"])

        # Configure the combobox dropdown dark theme(Combobox 드롭다운 다크 테마 스타일 설정)
        self._configure_combobox_style()

        # Language state (supports 2-language and 3-language modes), 언어 상태 (2가지 / 3가지 언어 통역 모드 지원)
        self.lang_count = 2
        self.lang1_code = "ko"
        self.lang2_code = "en"
        self.lang3_code = "ja"
        self.active_langs = ("ko", "en")
        self.mode_name = "KO⇄EN"
        self.is_mic_active = False

        # Fullscreen controls (F11 / Esc), 전체화면 제어
        self.is_fullscreen = fullscreen
        self.bind("<F11>", self.toggle_fullscreen)
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))
        self.bind("<Control-t>", lambda e: self._open_manual_test_dialog())

        if self.is_fullscreen:
            self.attributes("-fullscreen", True)

        # Main container(메인 컨테이너)
        self.container = tk.Frame(self, bg=self.colors["bg"])
        self.container.pack(fill=tk.BOTH, expand=True)

        # Create the two screens(2개 화면 생성)
        self.frame_lang_select = LanguageSelectFrame(self.container, self)
        self.frame_translator = TranslatorMainFrame(self.container, self)

        # Initial screen: language settings(초기 화면: 언어 설정)
        self.frame_lang_select.pack(fill=tk.BOTH, expand=True)
        self.frame_translator.pack_forget()

        self.protocol("WM_DELETE_WINDOW", self._handle_window_closing)

    def _configure_combobox_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "OMRID.TCombobox",
            fieldbackground=self.colors["panel_bg"],
            background=self.colors["border"],
            foreground=self.colors["fg"],
            arrowcolor=self.colors["fg"],
            bordercolor=self.colors["border"],
            lightcolor=self.colors["border"],
            darkcolor=self.colors["border"],
            padding=(8, 6),
        )
        style.map(
            "OMRID.TCombobox",
            fieldbackground=[("readonly", self.colors["panel_bg"])],
            foreground=[("readonly", self.colors["fg"])],
            selectbackground=[("readonly", self.colors["panel_bg"])],
            selectforeground=[("readonly", self.colors["fg"])],
        )
        self.option_add("*TCombobox*Listbox.font", (FONT_MAIN, 11))
        self.option_add("*TCombobox*Listbox.background", self.colors["panel_bg"])
        self.option_add("*TCombobox*Listbox.foreground", self.colors["fg"])
        self.option_add("*TCombobox*Listbox.selectBackground", self.colors["btn_blue"])
        self.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    # 화면 전환 제어
    def show_language_select(self):
        """Show the language settings screen(언어 설정 화면으로 이동"""
        if self.is_mic_active:
            self.trigger_mic_toggle(False)
        self.frame_translator.pack_forget()
        self.frame_lang_select.pack(fill=tk.BOTH, expand=True)

    def show_translator_screen(
        self,
        lang1: str,
        lang2: str,
        mode_name: str = "",
        lang3: Optional[str] = None,
    ):
        """Show the interpretation screen(실시간 통역 화면으로 이동)"""
        self.lang1_code = lang1
        self.lang2_code = lang2
        if lang3:
            self.lang_count = 3
            self.lang3_code = lang3
            self.active_langs = (lang1, lang2, lang3)
            self.mode_name = mode_name or f"{lang1.upper()}⇄{lang2.upper()}⇄{lang3.upper()}"
        else:
            self.lang_count = 2
            self.active_langs = (lang1, lang2)
            self.mode_name = mode_name or f"{lang1.upper()}⇄{lang2.upper()}"

        self.frame_lang_select.set_lang_count(self.lang_count)
        self.frame_translator.apply_languages(lang1, lang2, self.mode_name, lang3=lang3)
        self.frame_lang_select.pack_forget()
        self.frame_translator.pack(fill=tk.BOTH, expand=True)

        self._notify_languages_selected(lang1, lang2, self.mode_name, lang3=lang3)

    def _notify_languages_selected(
        self,
        lang1: str,
        lang2: str,
        mode_name: str,
        lang3: Optional[str] = None,
    ):
        if not self._on_languages_selected:
            return
        try:
            sig = inspect.signature(self._on_languages_selected)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            accepts_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
            if "lang3" in params or accepts_var_kw:
                self._on_languages_selected(lang1, lang2, mode_name, lang3=lang3)
            elif len(params) >= 4 or accepts_var_pos:
                self._on_languages_selected(lang1, lang2, mode_name, lang3)
            else:
                self._on_languages_selected(lang1, lang2, mode_name)
        except (TypeError, ValueError):
            self._on_languages_selected(lang1, lang2, mode_name)

    def toggle_lang_mode(self):
        """Switch between 2-language and 3-language modes.(2가지 언어 통역 모드 <-> 3가지 언어 통역 모드를 전환)"""
        next_count = 3 if self.lang_count == 2 else 2
        self.set_lang_mode(next_count)

    def set_lang_mode(self, lang_count: int):
        """Apply the selected language mode (2 or 3), 지정한 언어 수 모드(2 또는 3)를 적용"""
        if lang_count not in (2, 3):
            return
        self.lang_count = lang_count
        self.frame_lang_select.set_lang_count(lang_count)

        c1, c2, c3 = self.frame_lang_select.get_selected_codes()
        self.lang1_code = c1
        self.lang2_code = c2
        self.lang3_code = c3

        if lang_count == 3:
            self.active_langs = (c1, c2, c3)
            self.mode_name = f"{c1.upper()}⇄{c2.upper()}⇄{c3.upper()}"
        else:
            self.active_langs = (c1, c2)
            self.mode_name = f"{c1.upper()}⇄{c2.upper()}"

        if self.frame_translator.winfo_manager():
            lang3_arg = c3 if lang_count == 3 else None
            self.frame_translator.apply_languages(c1, c2, self.mode_name, lang3=lang3_arg)
            self._notify_languages_selected(c1, c2, self.mode_name, lang3=lang3_arg)
        else:
            self.frame_translator.update_mode_ui(lang_count, self.mode_name)

    # ----------------------------------------------------
    # 컨트롤러 이벤트 트리거 (View -> Controller)
    # ----------------------------------------------------
    def trigger_mic_toggle(self, requested_state: Optional[bool] = None):
        """Show the microphone toggle button(마이크 버튼 클릭 시 호출)"""
        next_state = (not self.is_mic_active) if requested_state is None else requested_state
        self.is_mic_active = next_state
        self.set_mic_state(next_state)
        if self._on_mic_toggle:
            self._on_mic_toggle(next_state)

    def set_voice(self, voice: str):
        """TTS 음성(M4 남성 / F4 여성)을 설정하고 UI 및 컨트롤러를 갱신합니다."""
        self.selected_voice = voice
        self.frame_lang_select.update_voice_ui(voice)
        if self._on_voice_toggle:
            self._on_voice_toggle(voice)

    def _open_manual_test_dialog(self):
        """Ctrl+T 수동 테스트 텍스트 입력창"""
        inp = simpledialog.askstring("테스트 입력 (Ctrl+T)", "테스트할 발화 문장을 입력하세요:")
        if inp and self._on_manual_test_input:
            self._on_manual_test_input(inp.strip())

    def _handle_window_closing(self):
        if self._on_close:
            self._on_close()
        self.destroy()

    # Thread-safe UI update methods (Controller -> View), (스레드 안전한 UI 갱신 메서드)
    def set_status(self, text: str):
        """Update the status label, thread-safe (상태 라벨 갱신, 스레드 안전)"""
        self.after(0, self.frame_translator.set_status, text)

    def set_mic_state(self, is_active: bool):
        """Update the microphone UI state, thread-safe (마이크 UI 상태 갱신, 스레드 안전)"""
        self.is_mic_active = is_active
        self.after(0, self.frame_translator.update_mic_ui, is_active)

    def display_speech_result(
        self,
        speaker_lang: str,
        original_text: str,
        target_lang: str,
        translated_text: str,
    ):
        """Keep the original text, display the translation, and append to the conversation history. Thread-safe(원문 유지 + 번역문 표시 및 대화 기록 누적)"""
        self.after(
            0,
            self.frame_translator.display_result,
            speaker_lang,
            original_text,
            target_lang,
            translated_text,
        )

    def display_multi_speech_result(
        self,
        speaker_lang: str,
        original_text: str,
        translations: dict[str, str],
    ):
        """Display the original text and multiple translations together. Thread-safe(3가지 언어 모드 등에서 원문 + 다중 번역문을 한 번에 표시)"""
        self.after(
            0,
            self.frame_translator.display_multi_result,
            speaker_lang,
            original_text,
            dict(translations),
        )

    def toggle_fullscreen(self, event=None):
        self.set_fullscreen(not self.is_fullscreen)

    def set_fullscreen(self, state: bool):
        self.is_fullscreen = state
        self.attributes("-fullscreen", self.is_fullscreen)
        if not self.is_fullscreen:
            self._set_geometry_centered(320, 480)

    def _set_geometry_centered(self, width: int = 320, height: int = 480):
        self.update_idletasks()
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")


# Shared widget: circular language mode toggle button at the bottom left(공용 위젯: 좌측 하단 원 모양 언어 모드 전환 버튼 (2언어 <-> 3언어))
class CircleModeButton(tk.Canvas):
    """Circular toggle button for 2-language and 3-language modes.(좌측 하단에 배치되는 원 모양 2언어/3언어 모드 토글 버튼)"""

    def __init__(
        self,
        parent,
        gui: OMRIDGui,
        command: Callable[[], None],
        size: int = 44,
        parent_bg: Optional[str] = None,
    ):
        bg_color = parent_bg or gui.colors["bg"]
        super().__init__(
            parent,
            width=size,
            height=size,
            bg=bg_color,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.gui = gui
        self._command = command
        self._size = size
        self._lang_count = gui.lang_count
        self._hovered = False

        pad = 2
        self._oval = self.create_oval(
            pad,
            pad,
            size - pad,
            size - pad,
            width=2,
        )
        font_size = 8 if size <= 40 else 9
        self._label = self.create_text(
            size / 2,
            size / 2,
            text="2언어",
            font=(FONT_MAIN, font_size, "bold"),
        )

        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self._redraw()

    def _on_click(self, event=None):
        if self._command:
            self._command()

    def _on_enter(self, event=None):
        self._hovered = True
        self._redraw()

    def _on_leave(self, event=None):
        self._hovered = False
        self._redraw()

    def set_mode(self, lang_count: int):
        self._lang_count = lang_count
        self._redraw()

    def _redraw(self):
        if self._lang_count == 3:
            fill = "#b48ef0" if self._hovered else self.gui.colors["accent_mode3"]
            outline = "#ffffff" if self._hovered else self.gui.colors["accent_l3"]
            fg = "#11111b"
            text = "3언어"
        else:
            fill = self.gui.colors["border"] if self._hovered else self.gui.colors["panel_bg"]
            outline = "#ffffff" if self._hovered else self.gui.colors["accent_l1"]
            fg = self.gui.colors["accent_l1"]
            text = "2언어"

        self.itemconfig(self._oval, fill=fill, outline=outline)
        self.itemconfig(self._label, text=text, fill=fg)


# Screen 1: Language selection (LanguageSelectFrame), (화면 1: 언어 직접 선택 화면)
class LanguageSelectFrame(tk.Frame):
    """
    [Language selection screen(언어 선택 화면)]
    - Select 2 or 3 languages from dropdown menus.(드롭다운에서 2개 또는 3개 언어 선택)
    - Swap or cycle languages; duplicate selections are replaced automatically.(언어 스왑 또는 순환 및 동일 언어 자동 교체)
    - Toggle the TTS voice (M4 male / F4 female), (TTS 음성 전환 (남성 M4 / 여성 F4))
    - Switch between 2-language and 3-language modes using the bottom-left button.(좌측 하단 버튼으로 2언어/3언어 모드 전환)
    - Start interpretation with the selected languages.(선택한 언어로 통역 시작)
    """

    def __init__(self, parent, gui: OMRIDGui):
        super().__init__(parent, bg=gui.colors["bg"])
        self.gui = gui
        self._lang_count = gui.lang_count

        lang_labels = [item["full"] for item in SUPPORTED_LANGUAGES]
        self.var_l1 = tk.StringVar(value=LANG_CODE_TO_INFO["ko"]["full"])
        self.var_l2 = tk.StringVar(value=LANG_CODE_TO_INFO["en"]["full"])
        self.var_l3 = tk.StringVar(value=LANG_CODE_TO_INFO["ja"]["full"])
        self._prev_l1 = self.var_l1.get()
        self._prev_l2 = self.var_l2.get()
        self._prev_l3 = self.var_l3.get()

        # Top title(상단 타이틀)
        self.top_frame = tk.Frame(self, bg=self.gui.colors["bg"])
        self.top_frame.pack(fill=tk.X, pady=(16, 10))

        self.title_lbl = tk.Label(
            self.top_frame,
            text="OMRID",
            font=(FONT_MAIN, 18, "bold"),
            fg=self.gui.colors["accent_l1"],
            bg=self.gui.colors["bg"],
        )
        self.title_lbl.pack()

        self.subtitle_lbl = tk.Label(
            self.top_frame,
            text="통역할 2가지 언어를 선택하세요",
            font=(FONT_MAIN, 10),
            fg=self.gui.colors["sub_fg"],
            bg=self.gui.colors["bg"],
        )
        self.subtitle_lbl.pack(pady=(2, 0))

        # Language selection area(중앙 언어 선택 영역)
        self.form_frame = tk.Frame(self, bg=self.gui.colors["bg"])
        self.form_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=4)

        # Language 1 card(언어 1 카드)
        self.card1 = tk.Frame(
            self.form_frame,
            bg=self.gui.colors["panel_bg"],
            highlightbackground=self.gui.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        self.card1.pack(fill=tk.X)

        self.lbl_l1 = tk.Label(
            self.card1,
            text="언어 1",
            font=(FONT_MAIN, 9, "bold"),
            fg=self.gui.colors["accent_l1"],
            bg=self.gui.colors["panel_bg"],
            anchor="w",
        )
        self.lbl_l1.pack(fill=tk.X, pady=(0, 6))

        self.cb_l1 = ttk.Combobox(
            self.card1,
            textvariable=self.var_l1,
            values=lang_labels,
            state="readonly",
            font=(FONT_MAIN, 11, "bold"),
            style="OMRID.TCombobox",
        )
        self.cb_l1.pack(fill=tk.X)
        self.cb_l1.bind("<<ComboboxSelected>>", self._on_l1_changed)

        # Swap or cycle languages(언어 스왑(⇅) / 순환(↻) 버튼)
        self.swap_wrap = tk.Frame(self.form_frame, bg=self.gui.colors["bg"])
        self.swap_wrap.pack(fill=tk.X, pady=10)

        self.btn_swap = tk.Button(
            self.swap_wrap,
            text="⇅ 언어 바꾸기",
            font=(FONT_MAIN, 9, "bold"),
            bg=self.gui.colors["border"],
            fg=self.gui.colors["fg"],
            activebackground=self.gui.colors["accent_l1"],
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            padx=14,
            pady=5,
            command=self._on_swap_clicked,
        )
        self.btn_swap.pack()

        # Language 2 card(언어 2 카드)
        self.card2 = tk.Frame(
            self.form_frame,
            bg=self.gui.colors["panel_bg"],
            highlightbackground=self.gui.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        self.card2.pack(fill=tk.X)

        self.lbl_l2 = tk.Label(
            self.card2,
            text="언어 2",
            font=(FONT_MAIN, 9, "bold"),
            fg=self.gui.colors["accent_l2"],
            bg=self.gui.colors["panel_bg"],
            anchor="w",
        )
        self.lbl_l2.pack(fill=tk.X, pady=(0, 6))

        self.cb_l2 = ttk.Combobox(
            self.card2,
            textvariable=self.var_l2,
            values=lang_labels,
            state="readonly",
            font=(FONT_MAIN, 11, "bold"),
            style="OMRID.TCombobox",
        )
        self.cb_l2.pack(fill=tk.X)
        self.cb_l2.bind("<<ComboboxSelected>>", self._on_l2_changed)

        # Language 3 card(3-language mode only), (3언어 모드일 때만 표시)
        self.card3 = tk.Frame(
            self.form_frame,
            bg=self.gui.colors["panel_bg"],
            highlightbackground=self.gui.colors["border"],
            highlightthickness=1,
            padx=12,
            pady=6,
        )

        self.lbl_l3 = tk.Label(
            self.card3,
            text="언어 3",
            font=(FONT_MAIN, 9, "bold"),
            fg=self.gui.colors["accent_l3"],
            bg=self.gui.colors["panel_bg"],
            anchor="w",
        )
        self.lbl_l3.pack(fill=tk.X, pady=(0, 4))

        self.cb_l3 = ttk.Combobox(
            self.card3,
            textvariable=self.var_l3,
            values=lang_labels,
            state="readonly",
            font=(FONT_MAIN, 10, "bold"),
            style="OMRID.TCombobox",
        )
        self.cb_l3.pack(fill=tk.X)
        self.cb_l3.bind("<<ComboboxSelected>>", self._on_l3_changed)

        # Bottom action area: voice settings, mode toggle, and start button(하단 액션 영역: 음성 설정, 모드 전환 및 통역 시작 버튼)
        self.bottom_frame = tk.Frame(self, bg=self.gui.colors["bg"])
        self.bottom_frame.pack(fill=tk.X, padx=20, pady=(8, 16))

        self.btn_voice = tk.Button(
            self.bottom_frame,
            text="🔊 음성: ♂ 남성 (M4)",
            font=(FONT_MAIN, 9, "bold"),
            bg=self.gui.colors["panel_bg"],
            fg=self.gui.colors["accent_l1"],
            activebackground=self.gui.colors["border"],
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            pady=6,
            command=self._on_voice_clicked,
        )
        self.btn_voice.pack(fill=tk.X, pady=(0, 10))
        self.update_voice_ui(self.gui.selected_voice)

        action_row = tk.Frame(self.bottom_frame, bg=self.gui.colors["bg"])
        action_row.pack(fill=tk.X)

        self.btn_mode_circle = CircleModeButton(
            action_row,
            gui=self.gui,
            command=self.gui.toggle_lang_mode,
            size=44,
            parent_bg=self.gui.colors["bg"],
        )
        self.btn_mode_circle.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_start = tk.Button(
            action_row,
            text="통역 시작 ▶",
            font=(FONT_MAIN, 12, "bold"),
            bg=self.gui.colors["btn_blue"],
            fg="#ffffff",
            activebackground="#2563eb",
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            pady=10,
            command=self._on_start_clicked,
        )
        self.btn_start.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.set_lang_count(self._lang_count)

    def set_lang_count(self, lang_count: int):
        """Switch between 2-language and 3-language selection layouts.(2언어 및 3언어 선택 UI 레이아웃 전환)"""
        self._lang_count = 3 if lang_count == 3 else 2
        self._ensure_distinct_languages()
        self.btn_mode_circle.set_mode(self._lang_count)

        if self._lang_count == 3:
            self.top_frame.pack_configure(pady=(10, 6))
            self.title_lbl.config(font=(FONT_MAIN, 16, "bold"))
            self.subtitle_lbl.config(
                text="통역할 3가지 언어를 선택하세요",
                font=(FONT_MAIN, 9),
            )
            self.form_frame.pack_configure(pady=2)
            self.card1.config(pady=6)
            self.lbl_l1.pack_configure(pady=(0, 4))
            self.cb_l1.config(font=(FONT_MAIN, 10, "bold"))
            self.swap_wrap.pack_configure(pady=4)
            self.btn_swap.config(text="↻ 언어 순환", pady=3)
            self.card2.config(pady=6)
            self.lbl_l2.pack_configure(pady=(0, 4))
            self.cb_l2.config(font=(FONT_MAIN, 10, "bold"))
            self.card3.pack(fill=tk.X, pady=(6, 0))
            self.bottom_frame.pack_configure(pady=(6, 12))
            self.btn_voice.config(pady=5)
            self.btn_voice.pack_configure(pady=(0, 8))
        else:
            self.card3.pack_forget()
            self.top_frame.pack_configure(pady=(16, 10))
            self.title_lbl.config(font=(FONT_MAIN, 18, "bold"))
            self.subtitle_lbl.config(
                text="통역할 2가지 언어를 선택하세요",
                font=(FONT_MAIN, 10),
            )
            self.form_frame.pack_configure(pady=4)
            self.card1.config(pady=10)
            self.lbl_l1.pack_configure(pady=(0, 6))
            self.cb_l1.config(font=(FONT_MAIN, 11, "bold"))
            self.swap_wrap.pack_configure(pady=10)
            self.btn_swap.config(text="⇅ 언어 바꾸기", pady=5)
            self.card2.config(pady=10)
            self.lbl_l2.pack_configure(pady=(0, 6))
            self.cb_l2.config(font=(FONT_MAIN, 11, "bold"))
            self.bottom_frame.pack_configure(pady=(8, 16))
            self.btn_voice.config(pady=6)
            self.btn_voice.pack_configure(pady=(0, 10))

    def _ensure_distinct_languages(self):
        """Ensure that languages 1, 2, and 3 are distinct.(언어 1, 2, 3이 서로 겹치지 않도록 함)"""
        l1 = self.var_l1.get()
        l2 = self.var_l2.get()
        l3 = self.var_l3.get()
        if l2 == l1:
            for item in SUPPORTED_LANGUAGES:
                if item["full"] != l1:
                    l2 = item["full"]
                    self.var_l2.set(l2)
                    break
        if l3 in (l1, l2):
            for item in SUPPORTED_LANGUAGES:
                if item["full"] not in (l1, l2):
                    l3 = item["full"]
                    self.var_l3.set(l3)
                    break
        self._prev_l1, self._prev_l2, self._prev_l3 = l1, l2, l3

    def get_selected_codes(self) -> tuple[str, str, str]:
        self._ensure_distinct_languages()
        c1 = LANG_FULL_TO_CODE.get(self.var_l1.get(), "ko")
        c2 = LANG_FULL_TO_CODE.get(self.var_l2.get(), "en")
        c3 = LANG_FULL_TO_CODE.get(self.var_l3.get(), "ja")
        return c1, c2, c3

    def _on_l1_changed(self, event=None):
        new_l1 = self.var_l1.get()
        if new_l1 == self.var_l2.get():
            self.var_l2.set(self._prev_l1)
            self._prev_l2 = self._prev_l1
        elif new_l1 == self.var_l3.get():
            self.var_l3.set(self._prev_l1)
            self._prev_l3 = self._prev_l1
        self._prev_l1 = new_l1

    def _on_l2_changed(self, event=None):
        new_l2 = self.var_l2.get()
        if new_l2 == self.var_l1.get():
            self.var_l1.set(self._prev_l2)
            self._prev_l1 = self._prev_l2
        elif new_l2 == self.var_l3.get():
            self.var_l3.set(self._prev_l2)
            self._prev_l3 = self._prev_l2
        self._prev_l2 = new_l2

    def _on_l3_changed(self, event=None):
        new_l3 = self.var_l3.get()
        if new_l3 == self.var_l1.get():
            self.var_l1.set(self._prev_l3)
            self._prev_l1 = self._prev_l3
        elif new_l3 == self.var_l2.get():
            self.var_l2.set(self._prev_l3)
            self._prev_l2 = self._prev_l3
        self._prev_l3 = new_l3

    def _on_swap_clicked(self):
        if self._lang_count == 3:
            l1, l2, l3 = self.var_l1.get(), self.var_l2.get(), self.var_l3.get()
            self.var_l1.set(l2)
            self.var_l2.set(l3)
            self.var_l3.set(l1)
            self._prev_l1, self._prev_l2, self._prev_l3 = l2, l3, l1
        else:
            l1, l2 = self.var_l1.get(), self.var_l2.get()
            self.var_l1.set(l2)
            self.var_l2.set(l1)
            self._prev_l1, self._prev_l2 = l2, l1

    def _on_start_clicked(self):
        code1, code2, code3 = self.get_selected_codes()
        if self._lang_count == 3:
            if len({code1, code2, code3}) < 3:
                return
            mode_name = f"{code1.upper()}⇄{code2.upper()}⇄{code3.upper()}"
            self.gui.show_translator_screen(code1, code2, mode_name, lang3=code3)
        else:
            if code1 == code2:
                return
            mode_name = f"{code1.upper()}⇄{code2.upper()}"
            self.gui.show_translator_screen(code1, code2, mode_name)

    def _on_voice_clicked(self):
        next_voice = "F4" if self.gui.selected_voice == "M4" else "M4"
        self.gui.set_voice(next_voice)

    def update_voice_ui(self, voice: str):
        if voice == "M4":
            self.btn_voice.config(
                text="🔊 음성: ♂ 남성 (M4)",
                fg=self.gui.colors["accent_l1"],
            )
        else:
            self.btn_voice.config(
                text="🔊 음성: ♀ 여성 (F4)",
                fg=self.gui.colors["accent_l2"],
            )


# Screen 2: Interpretation screen (TranslatorMainFrame), (화면 2: 실시간 통역 메인 화면)
class TranslatorMainFrame(tk.Frame):
    """
    [Interpretation screen(통역 화면)]
    - Header (32px): return to language settings, status, and microphone toggle.(상단 헤더 (32px): 언어 설정 복귀, 상태 표시 및 마이크 전환)
    - Content: display original text and translations in 2 or 3 language panels.(중앙 본문: 2개 또는 3개 언어 패널에 원문과 번역문 표시)
    - Footer (46px): language mode toggle and current mode.(하단 푸터 (46px): 언어 모드 전환 버튼 및 현재 모드 표시)
    """

    def __init__(self, parent, gui: OMRIDGui):
        super().__init__(parent, bg=gui.colors["bg"])
        self.gui = gui
        self.mode_name = "KO⇄EN"
        self._lang_count = gui.lang_count

        # 1. Header area (fixed height: 32px), (상단 헤더 영역 (높이 32px 고정))
        self.header_frame = tk.Frame(
            self,
            height=32,
            bg=self.gui.colors["header_bg"],
            padx=6,
        )
        self.header_frame.pack(fill=tk.X, side=tk.TOP)
        self.header_frame.pack_propagate(False)

        self.btn_back = tk.Button(
            self.header_frame,
            text="⚙ 언어 설정",
            font=(FONT_MAIN, 9, "bold"),
            bg=self.gui.colors["border"],
            fg=self.gui.colors["fg"],
            activebackground=self.gui.colors["accent_l1"],
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            padx=6,
            pady=1,
            command=self.gui.show_language_select,
        )
        self.btn_back.pack(side=tk.LEFT, pady=3)

        self.btn_mic = tk.Button(
            self.header_frame,
            text="🎤 마이크 켜기",
            font=(FONT_MAIN, 9, "bold"),
            bg=self.gui.colors["btn_green"],
            fg="#ffffff",
            activebackground="#059669",
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            padx=8,
            pady=1,
            command=self.gui.trigger_mic_toggle,
        )
        self.btn_mic.pack(side=tk.RIGHT, pady=3)

        self.status_lbl = tk.Label(
            self.header_frame,
            text="마이크 꺼짐 (대기)",
            font=(FONT_MAIN, 9, "bold"),
            fg=self.gui.colors["sub_fg"],
            bg=self.gui.colors["header_bg"],
        )
        self.status_lbl.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=4)

        # 2. Footer area (fixed height: 46px) with language mode toggle(하단 푸터 영역 (높이 46px 고정, 언어 모드 전환 버튼 포함))
        self.footer_frame = tk.Frame(
            self,
            height=46,
            bg=self.gui.colors["header_bg"],
            padx=8,
        )
        self.footer_frame.pack(fill=tk.X, side=tk.BOTTOM)
        self.footer_frame.pack_propagate(False)

        self.btn_mode_circle = CircleModeButton(
            self.footer_frame,
            gui=self.gui,
            command=self.gui.toggle_lang_mode,
            size=38,
            parent_bg=self.gui.colors["header_bg"],
        )
        self.btn_mode_circle.pack(side=tk.LEFT, pady=4)

        self.mode_lbl = tk.Label(
            self.footer_frame,
            text="2언어 통역 모드 · KO⇄EN",
            font=(FONT_MAIN, 9, "bold"),
            fg=self.gui.colors["sub_fg"],
            bg=self.gui.colors["header_bg"],
            anchor="w",
        )
        self.mode_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 4))

        # 3. Content area: text panels for 2 or 3 selected languages(중앙 콘텐츠 영역: 선택한 2개 또는 3개 언어의 텍스트 패널)
        self.content_frame = tk.Frame(
            self,
            bg=self.gui.colors["bg"],
            padx=6,
            pady=4,
        )
        self.content_frame.pack(fill=tk.BOTH, expand=True, side=tk.TOP)

        self.content_frame.rowconfigure(0, weight=1)
        self.content_frame.rowconfigure(1, weight=1)
        self.content_frame.rowconfigure(2, weight=0)
        self.content_frame.columnconfigure(0, weight=1)

        self.box_l1 = self._create_lang_box(
            self.content_frame,
            accent_color=self.gui.colors["accent_l1"],
            placeholder="이곳에 언어 1 내용이 표시됩니다.",
        )
        self.box_l1["frame"].grid(row=0, column=0, sticky="nsew", pady=(0, 3))

        self.box_l2 = self._create_lang_box(
            self.content_frame,
            accent_color=self.gui.colors["accent_l2"],
            placeholder="이곳에 언어 2 내용이 표시됩니다.",
        )
        self.box_l2["frame"].grid(row=1, column=0, sticky="nsew", pady=(3, 0))

        self.box_l3 = self._create_lang_box(
            self.content_frame,
            accent_color=self.gui.colors["accent_l3"],
            placeholder="이곳에 언어 3 내용이 표시됩니다.",
        )
        self.box_l3["frame"].grid(row=2, column=0, sticky="nsew", pady=(3, 0))
        self.box_l3["frame"].grid_remove()

    def _create_lang_box(self, parent, accent_color: str, placeholder: str) -> dict:
        frame = tk.Frame(
            parent,
            bg=self.gui.colors["panel_bg"],
            highlightbackground=self.gui.colors["border"],
            highlightthickness=1,
            padx=6,
            pady=3,
        )

        header = tk.Frame(frame, bg=self.gui.colors["panel_bg"])
        header.pack(fill=tk.X, pady=(0, 2))

        title_lbl = tk.Label(
            header,
            text="",
            font=(FONT_MAIN, 9, "bold"),
            fg=accent_color,
            bg=self.gui.colors["panel_bg"],
        )
        title_lbl.pack(side=tk.LEFT)

        tag_lbl = tk.Label(
            header,
            text="",
            font=(FONT_MAIN, 8),
            fg=self.gui.colors["sub_fg"],
            bg=self.gui.colors["panel_bg"],
        )
        tag_lbl.pack(side=tk.LEFT, padx=6)

        clear_btn = tk.Button(
            header,
            text="지우기",
            font=(FONT_MAIN, 7),
            bg=self.gui.colors["border"],
            fg=self.gui.colors["sub_fg"],
            activebackground=self.gui.colors["accent_l1"],
            activeforeground="#ffffff",
            relief="flat",
            cursor="hand2",
            padx=4,
            pady=0,
            command=lambda: self._clear_text_view(text_widget),
        )
        clear_btn.pack(side=tk.RIGHT)

        text_container = tk.Frame(frame, bg=self.gui.colors["panel_bg"])
        text_container.pack(fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(text_container, orient=tk.VERTICAL)
        text_widget = tk.Text(
            text_container,
            wrap=tk.WORD,
            font=(FONT_MAIN, 10),
            bg=self.gui.colors["panel_bg"],
            fg=self.gui.colors["fg"],
            insertbackground=self.gui.colors["fg"],
            selectbackground=self.gui.colors["accent_l1"],
            selectforeground="#ffffff",
            relief="flat",
            yscrollcommand=scrollbar.set,
            padx=4,
            pady=2,
            height=2,
        )
        scrollbar.config(command=text_widget.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        text_widget.insert(tk.END, placeholder)
        text_widget.config(state=tk.DISABLED)

        return {
            "frame": frame,
            "title": title_lbl,
            "tag": tag_lbl,
            "text": text_widget,
            "placeholder": placeholder,
            "has_content": False,
            "line_count": 0,
        }

    def _clear_text_view(self, text_widget: tk.Text):
        text_widget.config(state=tk.NORMAL)
        text_widget.delete("1.0", tk.END)
        text_widget.config(state=tk.DISABLED)
        for box in (self.box_l1, self.box_l2, self.box_l3):
            if box.get("text") is text_widget:
                box["has_content"] = False
                box["line_count"] = 0

    def update_mode_ui(self, lang_count: int, mode_name: str = ""):
        self._lang_count = 3 if lang_count == 3 else 2
        if mode_name:
            self.mode_name = mode_name
        self.btn_mode_circle.set_mode(self._lang_count)
        if self._lang_count == 3:
            self.mode_lbl.config(
                text=f"3언어 통역 모드 · {self.mode_name}",
                fg=self.gui.colors["accent_mode3"],
            )
        else:
            self.mode_lbl.config(
                text=f"2언어 통역 모드 · {self.mode_name}",
                fg=self.gui.colors["sub_fg"],
            )

    def apply_languages(
        self,
        lang1_code: str,
        lang2_code: str,
        mode_name: str = "",
        lang3: Optional[str] = None,
    ):
        """Apply the selected 2 or 3 languages to the panel headers and layout.(선택된 2개 또는 3개 언어를 패널 헤더와 레이아웃에 적용)"""
        is_three = bool(lang3)
        self._lang_count = 3 if is_three else 2
        if is_three and lang3:
            self.mode_name = mode_name or f"{lang1_code.upper()}⇄{lang2_code.upper()}⇄{lang3.upper()}"
        else:
            self.mode_name = mode_name or f"{lang1_code.upper()}⇄{lang2_code.upper()}"

        info1 = LANG_CODE_TO_INFO.get(lang1_code, {"full": lang1_code.upper()})
        info2 = LANG_CODE_TO_INFO.get(lang2_code, {"full": lang2_code.upper()})

        self.box_l1["title"].config(text=info1["full"])
        self.box_l1["tag"].config(text="(언어 1)")
        self.box_l1["placeholder"] = f"{info1['full']} 발화 또는 번역문이 여기에 표시됩니다."
        self._reset_box_content(self.box_l1)

        self.box_l2["title"].config(text=info2["full"])
        self.box_l2["tag"].config(text="(언어 2)")
        self.box_l2["placeholder"] = f"{info2['full']} 발화 또는 번역문이 여기에 표시됩니다."
        self._reset_box_content(self.box_l2)

        if is_three and lang3:
            info3 = LANG_CODE_TO_INFO.get(lang3, {"full": lang3.upper()})
            self.box_l3["title"].config(text=info3["full"])
            self.box_l3["tag"].config(text="(언어 3)")
            self.box_l3["placeholder"] = f"{info3['full']} 발화 또는 번역문이 여기에 표시됩니다."
            self._reset_box_content(self.box_l3)

            self.box_l1["frame"].grid_configure(pady=(0, 2))
            self.box_l2["frame"].grid_configure(pady=(2, 2))
            self.box_l3["frame"].grid(row=2, column=0, sticky="nsew", pady=(2, 0))
            self.content_frame.rowconfigure(2, weight=1)
            self.set_status(f"{lang1_code.upper()}⇄{lang2_code.upper()}⇄{lang3.upper()} 대기")
        else:
            self.box_l3["frame"].grid_remove()
            self.content_frame.rowconfigure(2, weight=0)
            self.box_l1["frame"].grid_configure(pady=(0, 3))
            self.box_l2["frame"].grid_configure(pady=(3, 0))
            self.set_status(f"{lang1_code.upper()} ⇄ {lang2_code.upper()} 대기 중")

        self.update_mode_ui(self._lang_count, self.mode_name)

    def _reset_box_content(self, box_dict: dict):
        box_dict["has_content"] = False
        box_dict["line_count"] = 0
        box_dict["text"].config(state=tk.NORMAL)
        box_dict["text"].delete("1.0", tk.END)
        box_dict["text"].insert(tk.END, box_dict["placeholder"])
        box_dict["text"].config(state=tk.DISABLED)

    def _get_lang_box_map(self) -> dict[str, dict]:
        mapping = {
            self.gui.lang1_code: self.box_l1,
            self.gui.lang2_code: self.box_l2,
        }
        if self._lang_count == 3 and self.gui.lang3_code:
            mapping[self.gui.lang3_code] = self.box_l3
        return mapping

    def display_result(
        self,
        speaker_lang: str,
        original_text: str,
        target_lang: str,
        translated_text: str,
    ):
        """Append the original text to the speaker's panel and the translation to the target language panel.(원문은 발화자 언어 칸에, 번역문은 상대 언어 칸에 누적 표시)"""
        box_map = self._get_lang_box_map()
        if speaker_lang in box_map and target_lang in box_map and speaker_lang != target_lang:
            self._append_entry(box_map[speaker_lang], original_text, is_original=True)
            self._append_entry(box_map[target_lang], translated_text, is_original=False)
            return

        l1 = self.gui.lang1_code
        l2 = self.gui.lang2_code
        if speaker_lang == l1 or (speaker_lang != l2 and target_lang == l2):
            self._append_entry(self.box_l1, original_text, is_original=True)
            self._append_entry(self.box_l2, translated_text, is_original=False)
        else:
            self._append_entry(self.box_l2, original_text, is_original=True)
            self._append_entry(self.box_l1, translated_text, is_original=False)

    def display_multi_result(
        self,
        speaker_lang: str,
        original_text: str,
        translations: dict[str, str],
    ):
        """Append the original text to the speaker's panel and each translation to its corresponding active language panel.(원문은 발화자 언어 칸에, 각 번역문은 해당 활성 언어 칸에 누적 표시)"""
        box_map = self._get_lang_box_map()
        speaker_box = box_map.get(speaker_lang, self.box_l1)
        self._append_entry(speaker_box, original_text, is_original=True)

        for lang_code, trans_text in translations.items():
            target_box = box_map.get(lang_code)
            if target_box is not None and target_box is not speaker_box:
                self._append_entry(target_box, trans_text, is_original=False)

    MAX_HISTORY_LINES = 100

    def _append_entry(self, box_dict: dict, text: str, is_original: bool):
        widget = box_dict["text"]
        widget.config(state=tk.NORMAL)

        if not box_dict["has_content"]:
            widget.delete("1.0", tk.END)
            box_dict["has_content"] = True
            box_dict["line_count"] = 0
        else:
            if box_dict.get("line_count", 0) >= self.MAX_HISTORY_LINES:
                widget.delete("1.0", "2.0")
            else:
                box_dict["line_count"] = box_dict.get("line_count", 0) + 1
            widget.insert(tk.END, "\n")

        if box_dict["line_count"] == 0:
            box_dict["line_count"] = 1

        prefix = "[원문] " if is_original else "[번역] "
        widget.insert(tk.END, f"{prefix}{text.strip()}")
        widget.see(tk.END)
        widget.config(state=tk.DISABLED)

    def update_mic_ui(self, is_active: bool):
        if is_active:
            self.btn_mic.config(
                text="⏹ 마이크 끄기",
                bg=self.gui.colors["btn_red"],
                activebackground="#dc2626",
            )
            self.status_lbl.config(
                text="🎙️ 마이크 켜짐 (듣는 중...)",
                fg="#f38ba8",
            )
        else:
            self.btn_mic.config(
                text="🎤 마이크 켜기",
                bg=self.gui.colors["btn_green"],
                activebackground="#059669",
            )
            self.status_lbl.config(
                text="마이크 꺼짐 (대기)",
                fg=self.gui.colors["sub_fg"],
            )

    def set_status(self, text: str):
        self.status_lbl.config(text=text)


def run():
    """Entry point for standalone GUI testing and preview.(GUI 단독 테스트 및 프리뷰 진입점)"""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            user32 = ctypes.windll.user32
            h_winsta = user32.OpenWindowStationW("WinSta0", False, 0x10000000)
            if h_winsta:
                user32.SetProcessWindowStation(h_winsta)
            h_desk = user32.OpenDesktopW("Default", 0, False, 0x10000000)
            if h_desk:
                user32.SetThreadDesktop(h_desk)
        except Exception:
            pass

    app = OMRIDGui(fullscreen=False)
    app.mainloop()


if __name__ == "__main__":
    run()