<p align="center">
  <img src="images/OMRID_logo.png" alt="OMRID logo" width="350">
</p>

# Offline Multilingual Response & Interpretation Device
**A Capstone Design Project**

<img alt="Platform: Raspberry Pi 5" src="https://img.shields.io/badge/Platform-Raspberry%20Pi%205-A22846?style=flat-square"> <img alt="Operation: Offline" src="https://img.shields.io/badge/Operation-Offline-287D74?style=flat-square"> <img alt="Source code license: MIT" src="https://img.shields.io/badge/Source%20Code-MIT-52657A?style=flat-square"> <img alt="Interpretation modes: 2 or 3 languages" src="https://img.shields.io/badge/Modes-2%20%2F%203%20Languages-5B7FA6?style=flat-square"> <img alt="Project: Capstone Design" src="https://img.shields.io/badge/Project-Capstone%20Design-8066A6?style=flat-square"> <img alt="Interpretation: Consecutive" src="https://img.shields.io/badge/Interpretation-Consecutive-287D74?style=flat-square"> <img alt="Interface: Touchscreen" src="https://img.shields.io/badge/Interface-Touchscreen-5B7FA6?style=flat-square"> <img alt="Speech: Recognition and Synthesis" src="https://img.shields.io/badge/Speech-Recognition%20%2B%20Synthesis-B47D50?style=flat-square">

[English](#english) &nbsp; | &nbsp; [한국어](#한국어)

<br>

<img src="images/omrid-device.png" alt="OMRID device: front and side views" width="700">

<img src="images/language-selection.png" alt="OMRID device: front and side views" width="500">


</div>

---

# English

### Contents

| | |
| --- | --- |
| [1. Introduction](#1-introduction) | [6. Running and Using OMRID](#6-running-and-using-omrid) |
| [2. Features](#2-features) | [7. Project Structure](#7-project-structure) |
| [3. System Overview](#3-system-overview) | [8. Supported Languages and Notes](#8-supported-languages-and-notes) |
| [4. Requirements and Environment](#4-requirements-and-environment) | [9. Evaluation and References](#9-evaluation-and-references) |
| [5. Installation](#5-installation) | [10. Licenses and Attribution](#10-licenses-and-attribution) |

---

## 1. Introduction

OMRID (Offline Multilingual Response & Interpretation Device) is an offline consecutive interpretation device based on the Raspberry Pi 5.

It recognizes the user's speech, translates it into the selected language, displays the original and translated text on the screen, and speaks the translation.

Once the required models and software have been prepared, the interpretation process can run locally without an internet connection.

---

## 2. Features

- **Consecutive interpretation:** Recognizes and translates spoken input, displays the original and translated text, and speaks the translation.
- **Two- and three-language modes:** Select two or three languages. In three-language mode, speech is translated into the other two selected languages.
- **Touchscreen interface:** Select languages and turn the microphone on or off through the graphical interface.
- **Voice selection:** Choose between the M4 male voice and F4 female voice for speech output.
- **Offline operation:** Run locally without an internet connection after preparing the necessary models and software packages.

---

## 3. System Overview

OMRID processes speech in the following order:

> **Microphone → Silero VAD → Cohere Transcribe → Gemma → Supertonic → Speaker**

1. **Microphone:** Captures the user's speech.
2. **Silero VAD:** Detects speech segments in the audio input.
3. **Cohere Transcribe 2.0 Nano:** Converts detected speech into text.
4. **Gemma 4 E2B:** Translates the recognized text into the other selected language or languages.
5. **Supertonic 3:** Converts the translated text into speech.
6. **Speaker:** Plays the translated speech.

The original and translated text are also displayed in the graphical interface.

---

## 4. Requirements and Environment

### Hardware

- **Device:** Raspberry Pi 5 with 8 GB of RAM
- **Microphone:** USB microphone
- **Speaker:** USB speaker
- **Display:** 3.5-inch touchscreen

### Raspberry Pi Environment

- **Operating system:** Debian GNU/Linux 13.8 (trixie)
- **Architecture:** 64-bit ARM (aarch64)
- **Kernel:** `6.18.65+rpt-rpi-2712`
- **System Python:** 3.13.5
- **Installed system packages:** `python3-tk`, `libportaudio2`, `libsndfile1`, `build-essential`, `git`, and `libasound2-plugins`

### Memory Usage and Speech Recognition Settings

- The default speech recognition setting is INT8, which was used in the paper's evaluation.
- OMRID operated successfully with INT8 on a Raspberry Pi 5 with 8 GB of RAM, with no noticeable slowdown during actual use.
- BF16 can be selected as an alternative on memory-constrained devices. During the observed Windows run with BF16, the Python process used less than 3 GB of memory.
- During a Raspberry Pi 5 run with BF16, approximately 6.0 GiB of physical memory usage was observed, including memory-mapped model files.

> [!NOTE]
> These figures are observations from specific environments, not verified minimum requirements. Memory usage can vary depending on the system, settings, and measurement method.

The required models and software packages must be prepared in advance for offline operation.

---

## 5. Installation

> [!IMPORTANT]
> The following instructions are based on the Raspberry Pi environment described above. An internet connection is required to download the project, packages, and models. The installation procedure and pinned package versions have not yet been verified in a clean environment.

### 1. Download the Project

If Git is not installed, install it:

```bash
sudo apt update
sudo apt install git
```

Clone the repository and enter the project directory:

```bash
git clone https://github.com/SiraLHS/OMRID.git OMRID
cd OMRID
```

### 2. Create and Activate a Virtual Environment

Install the required system packages:

```bash
sudo apt install python3-venv python3-tk libportaudio2 libsndfile1 build-essential libasound2-plugins
```

Create and activate a virtual environment inside the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python Packages

```bash
python -m pip install \
  numpy==2.5.4 \
  scipy==1.18.1 \
  sounddevice==0.5.6 \
  onnxruntime==1.31.1 \
  silero-vad==6.2.3 \
  pybind11 \
  torch==2.15.0 \
  transformers==5.27.0 \
  accelerate==1.16.0 \
  llama-cpp-python==0.3.36
```

### 4. Download the Models

Follow the README instructions in each model folder to download the models:

- Cohere Transcribe 2.0 Nano: `models/cohere-transcribe-2.0-nano/`
- Gemma 4 E2B: `models/gemma-4-E2B-it-qat-q4_0-gguf/`
- Supertonic 3: `models/supertonic-3/`

For Silero VAD (Linux / Raspberry Pi), run `bash build.sh` once in the project directory to compile `silero_vad.cpp`. It downloads the ONNX Runtime C++ libraries into `~/.cache/omrid-ort/` during the first build. (On Windows, `build.sh` is not required.)

### 5. Check the Microphone and Speaker

Connect the microphone and speaker, and check that they are selected as the input and output devices in the operating system's audio settings.

To list the audio devices recognized by Python:

```bash
python -m sounddevice
```

---

## 6. Running and Using OMRID

### 1. Start the Program

Open a terminal in the project directory and run:

```bash
bash run.sh
```

If a `.venv` virtual environment exists in the project directory, `run.sh` activates it automatically.

The models are loaded before the program interface appears. Loading may take some time; wait until the language selection screen appears.

### 2. Select Languages

Choose two-language or three-language mode, then select the languages for interpretation.

### 3. Select a Voice

Choose the voice that will speak the translations:

- **M4:** Male voice
- **F4:** Female voice

### 4. Start Interpretation

Press the start interpretation button to move to the interpretation screen.

### 5. Turn On the Microphone

Press the microphone button and speak in one of the selected languages. The recognized original text and translation are displayed, and the translation is played through the speaker.

Press the microphone button again to stop speech input.

---

## 7. Project Structure

```text
OMRID/
├── main.py                              # Main controller and entry point
├── gui.py                               # Touchscreen user interface
├── Silero_VAD.py                        # Voice activity detection (Python wrapper)
├── transcribe_nano.py                   # Speech recognition
├── gemma.py                             # Text translation
├── supertonic_tts.py                    # Speech synthesis and playback
├── run.sh                               # Program launch script
└── models/
    ├── cohere-transcribe-2.0-nano/       # Speech recognition model
    ├── gemma-4-E2B-it-qat-q4_0-gguf/    # Translation model
    ├── supertonic-3/                    # Speech synthesis model
    └── Silero_VAD.py/
        ├── silero_vad.cpp               # C++ native Silero VAD module
        └── build.sh                     # One-time build script for silero_vad.cpp
```

- `main.py` connects the interface and model modules and controls the interpretation process.
- `gui.py` provides language and voice selection, microphone controls, and the interpretation screen.
- `Silero_VAD.py` detects speech segments in microphone input by calling the native C++ module compiled from `models/Silero_VAD.py/silero_vad.cpp` via `build.sh`.
- `transcribe_nano.py` uses Cohere Transcribe 2.0 Nano to convert detected speech into text.
- `gemma.py` uses Gemma to translate the recognized text.
- `supertonic_tts.py` uses Supertonic 3 to convert translated text into speech.
- `run.sh` starts the program and activates the project's `.venv` if it exists.
- `models/` holds the downloaded model files. Refer to the README in each model folder for download instructions. The Silero VAD model is provided through the `silero-vad` Python package.

---

## 8. Supported Languages and Notes

### Speech Recognition and Language Selection

Cohere Transcribe 2.0 Nano supports the following 14 languages. They can also be selected in the OMRID interface:

Korean, English, Japanese, Chinese, Spanish, French, German, Italian, Portuguese, Greek, Dutch, Polish, Vietnamese, and Arabic.

### Speech Output

The current Supertonic speech synthesis module uses specific language tags for Korean, English, and Japanese. A common language tag is used for the other selectable languages, so output quality may vary and has not been verified to the same extent.

An earlier OMRID configuration was tested for speech output in Korean, English, and Japanese and for operation in two- and three-language modes. Those observations do not establish that every language combination works identically in the current configuration.

The paper evaluated speech recognition and translation between Korean and English. Speech output quality and other language combinations were not quantitatively evaluated.

### Notes

- OMRID performs consecutive interpretation after detecting speech; it is not a simultaneous interpretation system.
- Speech recognition and translation quality can vary with pronunciation, background noise, and language combination.
- The necessary models and packages must be prepared in advance for offline use.

---

## 9. Evaluation and References

The paper evaluated OMRID's speech recognition and translation using Korean and English speech. The following results apply to the evaluation materials and conditions described below.

### Evaluation Conditions

- **Device stated in the paper:** Raspberry Pi 5 with 8 GB of RAM
- **Speech recognition:** Cohere Transcribe 2.0 Nano; the paper's system diagram identifies it as INT8
- **Translation:** Gemma 4 E2B
- **Evaluation materials:** Chapter 1 of *Alice's Adventures in Wonderland* and Korean and English FLEURS speech
- **FLEURS:** 270 Korean–English parallel sentence pairs; 270 speech samples evaluated in each direction
- **Processing:** Speech segments were separated using Silero VAD. Some low-volume English FLEURS audio was volume-adjusted before VAD processing.

| Evaluation material | Direction | CER ↓ | LaBSE similarity |
| --- | --- | ---: | ---: |
| Alice, Chapter 1 | Korean → English | 2.53% | 0.9470 |
| Alice, Chapter 1 | English → Korean | 1.41% | 0.9535 |
| FLEURS | Korean → English | 6.41% | 0.9672 |
| FLEURS | English → Korean | 3.27% | 0.9892 |

CER measures speech recognition error; lower is better. LaBSE indicates semantic similarity between a reference translation and the generated translation; it is not a percentage of translation accuracy.

These results alone do not establish performance for other languages, three-language mode, speech output quality, or all noise and speaking conditions.

### References

- *Implementation and Evaluation of OMRID, an Offline Consecutive Interpretation Device Based on Raspberry Pi 5*
- *Alice's Adventures in Wonderland*, Chapter 1
- FLEURS speech dataset

---

## 10. Licenses and Attribution

### OMRID Source Code

The OMRID source code is released under the MIT License. See the [LICENSE](LICENSE) file for details.

### Third-Party Code

Parts of `supertonic_tts.py` are similar to the official Supertonic Python example. The Supertonic example code is released under the MIT License, separately from the Supertonic model.

For the source and license notice, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Models

Model weights are not included in this repository and must be prepared separately. Each model is subject to its own license and terms of use.

- [Silero VAD](https://github.com/snakers4/silero-vad) — MIT License
- [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) — Apache License 2.0
- Gemma 4 E2B — Apache License 2.0
- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) — [OpenRAIL-M License](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE)

Please review the applicable license and terms before using each model.

---

# 한국어

### 목차

| | |
| --- | --- |
| [1. 프로젝트 소개](#1-프로젝트-소개) | [6. 실행 및 사용 방법](#6-실행-및-사용-방법) |
| [2. 주요 기능](#2-주요-기능) | [7. 프로젝트 구조](#7-프로젝트-구조) |
| [3. 시스템 구성](#3-시스템-구성) | [8. 지원 언어와 주의 사항](#8-지원-언어와-주의-사항) |
| [4. 준비물 및 실행 환경](#4-준비물-및-실행-환경) | [9. 성능 평가 및 참고 자료](#9-성능-평가-및-참고-자료) |
| [5. 설치 방법](#5-설치-방법) | [10. 라이선스 및 출처](#10-라이선스-및-출처) |

---

## 1. 프로젝트 소개

OMRID(Offline Multilingual Response & Interpretation Device)는 Raspberry Pi 5를 기반으로 하는 오프라인 순차 통역 장치입니다.

사용자의 음성을 인식하고 선택한 언어로 번역한 뒤, 원문과 번역문을 화면에 표시하고 번역 결과를 음성으로 출력합니다.

필요한 모델과 소프트웨어를 미리 준비하면 인터넷 연결 없이 장치 내부에서 통역 과정을 수행할 수 있습니다.

---

## 2. 주요 기능

- **순차 통역:** 입력된 음성을 인식하고 번역한 뒤, 원문과 번역문을 화면에 표시하고 번역 결과를 음성으로 출력합니다.
- **2언어·3언어 모드:** 통역할 언어를 두 개 또는 세 개 선택할 수 있습니다. 3언어 모드에서는 발화 내용을 나머지 두 언어로 번역합니다.
- **터치스크린 인터페이스:** 그래픽 화면에서 언어를 선택하고 마이크를 켜거나 끌 수 있습니다.
- **음성 선택:** 음성 출력에 사용할 M4 남성 음성과 F4 여성 음성을 선택할 수 있습니다.
- **오프라인 동작:** 필요한 모델과 소프트웨어 패키지를 미리 준비하면 인터넷 연결 없이 장치 내부에서 동작합니다.

---

## 3. 시스템 구성

OMRID는 다음 순서로 음성을 처리합니다.

> **마이크 → Silero VAD → Cohere Transcribe → Gemma → Supertonic → 스피커**

1. **마이크:** 사용자의 음성을 입력받습니다.
2. **Silero VAD:** 입력된 오디오에서 음성 구간을 감지합니다.
3. **Cohere Transcribe 2.0 Nano:** 감지된 음성을 텍스트로 변환합니다.
4. **Gemma 4 E2B:** 인식된 텍스트를 선택한 다른 언어로 번역합니다.
5. **Supertonic 3:** 번역된 텍스트를 음성으로 변환합니다.
6. **스피커:** 번역된 음성을 출력합니다.

원문과 번역문은 GUI 화면에도 표시됩니다.

---

## 4. 준비물 및 실행 환경

### 하드웨어

- **장치:** Raspberry Pi 5, RAM 8GB
- **마이크:** USB 마이크
- **스피커:** USB 스피커
- **디스플레이:** 3.5인치 터치 디스플레이

### Raspberry Pi 실행 환경

- **운영체제:** Debian GNU/Linux 13.8 (trixie)
- **아키텍처:** 64비트 ARM (aarch64)
- **커널:** `6.18.65+rpt-rpi-2712`
- **시스템 Python:** 3.13.5
- **설치된 시스템 패키지:** `python3-tk`, `libportaudio2`, `libsndfile1`, `build-essential`, `git`, `libasound2-plugins`

### 메모리 사용량 및 음성 인식 설정

- 음성 인식의 기본 설정은 논문 평가에 사용한 INT8입니다.
- RAM 8GB Raspberry Pi 5에서 INT8 설정으로 정상 작동했으며, 실제 사용 중 체감할 정도의 속도 저하는 없었습니다.
- 메모리가 제한된 기기에서는 BF16을 대안으로 선택할 수 있습니다. Windows에서 BF16으로 실행했을 때, 확인한 작동 기간 동안 Python 프로세스의 메모리 사용량은 3GB 미만이었습니다.
- Raspberry Pi 5에서 BF16으로 실행했을 때는 mmap 모델 파일을 포함해 약 6.0 GiB의 물리 메모리 사용이 관찰되었습니다.

> [!NOTE]
> 위 수치는 특정 환경에서의 관찰값이며, 검증된 최소 요구 사양은 아닙니다. 메모리 사용량은 시스템, 실행 설정, 측정 방식에 따라 달라질 수 있습니다.

오프라인으로 실행하려면 필요한 모델과 소프트웨어 패키지를 미리 준비해야 합니다.

---

## 5. 설치 방법

> [!IMPORTANT]
> 다음은 앞에서 소개한 Raspberry Pi 환경을 기준으로 한 설치 순서입니다. 프로젝트, 패키지, 모델을 다운로드할 때는 인터넷 연결이 필요합니다. 설치 절차와 아래의 고정 패키지 버전은 새 환경에서 아직 검증되지 않았습니다.

### 1. 프로젝트 다운로드

Git이 설치되어 있지 않다면 설치합니다.

```bash
sudo apt update
sudo apt install git
```

저장소를 복제하고 프로젝트 폴더로 이동합니다.

```bash
git clone https://github.com/SiraLHS/OMRID.git OMRID
cd OMRID
```

### 2. 가상환경 생성 및 활성화

필요한 시스템 패키지를 설치합니다.

```bash
sudo apt install python3-venv python3-tk libportaudio2 libsndfile1 build-essential libasound2-plugins
```

프로젝트 폴더 안에 가상환경을 만들고 활성화합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Python 패키지 설치

```bash
python -m pip install \
  numpy==2.5.4 \
  scipy==1.18.1 \
  sounddevice==0.5.6 \
  onnxruntime==1.31.1 \
  silero-vad==6.2.3 \
  pybind11 \
  torch==2.15.0 \
  transformers==5.27.0 \
  accelerate==1.16.0 \
  llama-cpp-python==0.3.36
```

### 4. 모델 다운로드

각 모델 폴더의 README에 있는 안내에 따라 모델을 다운로드합니다.

- Cohere Transcribe 2.0 Nano: `models/cohere-transcribe-2.0-nano/`
- Gemma 4 E2B: `models/gemma-4-E2B-it-qat-q4_0-gguf/`
- Supertonic 3: `models/supertonic-3/`

Silero VAD는 Linux/Raspberry Pi 환경에서 프로젝트 폴더 내 `bash build.sh`를 1회 실행해 `silero_vad.cpp`를 빌드합니다. 최초 실행 시 ONNX Runtime C++ 라이브러리를 `~/.cache/omrid-ort/`에 내려받습니다. (Windows에서는 실행하지 않아도 됩니다.)

### 5. 마이크·스피커 확인

마이크와 스피커를 연결하고, 운영체제의 오디오 설정에서 각각 입력·출력 장치로 선택되어 있는지 확인합니다.

Python에서 인식한 오디오 장치 목록은 다음 명령어로 확인할 수 있습니다.

```bash
python -m sounddevice
```

---

## 6. 실행 및 사용 방법

### 1. 프로그램 실행

프로젝트 폴더에서 터미널을 열고 다음 명령어를 실행합니다.

```bash
bash run.sh
```

프로젝트 폴더에 `.venv` 가상환경이 있으면 `run.sh`가 자동으로 활성화합니다.

프로그램 화면이 나타나기 전에 모델을 불러옵니다. 모델 로딩에 시간이 걸릴 수 있으므로 언어 선택 화면이 나타날 때까지 기다려 주세요.

### 2. 언어 선택

2언어 모드 또는 3언어 모드를 선택한 뒤, 통역에 사용할 언어를 지정합니다.

### 3. 음성 선택

번역 결과를 읽어줄 음성을 선택합니다.

- **M4:** 남성 음성
- **F4:** 여성 음성

### 4. 통역 시작

통역 시작 버튼을 눌러 통역 화면으로 이동합니다.

### 5. 마이크 켜기

마이크 버튼을 누른 뒤, 선택한 언어 중 하나로 말합니다. 인식된 원문과 번역문이 화면에 표시되고, 번역 결과가 스피커로 출력됩니다.

마이크 버튼을 다시 누르면 음성 입력이 중지됩니다.

---

## 7. 프로젝트 구조

```text
OMRID/
├── main.py                              # 메인 제어 및 실행 진입점
├── gui.py                               # 터치스크린 사용자 인터페이스
├── Silero_VAD.py                        # 음성 구간 감지 (Python 래퍼)
├── transcribe_nano.py                   # 음성 인식
├── gemma.py                             # 텍스트 번역
├── supertonic_tts.py                    # 음성 합성 및 재생
├── run.sh                               # 프로그램 실행 스크립트
└── models/
    ├── cohere-transcribe-2.0-nano/       # 음성 인식 모델
    ├── gemma-4-E2B-it-qat-q4_0-gguf/    # 번역 모델
    ├── supertonic-3/                    # 음성 합성 모델
    └── Silero_VAD.py/
        ├── silero_vad.cpp               # C++ 네이티브 Silero VAD 모듈
        └── build.sh                     # silero_vad.cpp 1회 빌드 스크립트
```

- `main.py`는 인터페이스와 각 모델 모듈을 연결하고 통역 과정을 제어합니다.
- `gui.py`는 언어·음성 선택 화면, 마이크 제어 및 통역 결과 화면을 제공합니다.
- `Silero_VAD.py`는 `models/Silero_VAD.py/build.sh`로 `silero_vad.cpp`를 컴파일한 네이티브 C++ 모듈을 호출해 마이크 입력에서 음성 구간을 감지합니다.
- `transcribe_nano.py`는 Cohere Transcribe 2.0 Nano를 이용해 감지된 음성을 텍스트로 변환합니다.
- `gemma.py`는 Gemma를 이용해 인식된 텍스트를 번역합니다.
- `supertonic_tts.py`는 Supertonic 3를 이용해 번역된 텍스트를 음성으로 변환합니다.
- `run.sh`는 프로그램을 실행하며, 프로젝트 폴더에 `.venv`가 있으면 자동으로 활성화합니다.
- `models/`는 다운로드한 모델 파일을 두는 폴더입니다. 각 모델 폴더의 README에서 다운로드 방법을 확인할 수 있습니다. Silero VAD 모델은 `silero-vad` Python 패키지를 통해 제공됩니다.

---

## 8. 지원 언어와 주의 사항

### 음성 인식 및 언어 선택

Cohere Transcribe 2.0 Nano는 다음 14개 언어를 지원합니다. OMRID 화면에서도 이 언어들을 선택할 수 있습니다.

한국어, 영어, 일본어, 중국어, 스페인어, 프랑스어, 독일어, 이탈리아어, 포르투갈어, 그리스어, 네덜란드어, 폴란드어, 베트남어, 아랍어

### 음성 출력

현재 Supertonic 음성 합성 모듈은 한국어, 영어, 일본어에 대해 각각의 언어 태그를 사용합니다. 그 밖의 선택 언어에는 공통 언어 태그가 적용되므로, 음성 출력 품질이 다를 수 있으며 같은 범위로 검증된 것은 아닙니다.

이전 OMRID 구성에서는 한국어·영어·일본어를 이용한 음성 출력과 2언어·3언어 모드 동작을 확인했습니다. 다만 이 확인만으로 현재 구성의 모든 언어 조합이 동일하게 동작한다고 단정할 수는 없습니다.

논문에서는 한국어와 영어 간 음성 인식 및 번역을 평가했습니다. 음성 출력 품질이나 다른 언어 조합은 정량적으로 평가하지 않았습니다.

### 주의 사항

- OMRID는 발화가 감지된 후 처리하는 순차 통역 방식이며, 동시통역 방식은 아닙니다.
- 화자의 발음, 주변 소음, 언어 조합에 따라 음성 인식과 번역 품질이 달라질 수 있습니다.
- 오프라인으로 사용하려면 필요한 모델과 패키지를 미리 준비해야 합니다.

---

## 9. 성능 평가 및 참고 자료

논문에서는 한국어와 영어 음성 자료를 사용해 OMRID의 음성 인식 및 번역 결과를 평가했습니다. 아래 결과는 해당 평가 자료와 조건에 따른 것입니다.

### 평가 조건

- **논문에 기재된 장치:** Raspberry Pi 5, RAM 8GB
- **음성 인식:** Cohere Transcribe 2.0 Nano. 논문의 시스템 구성도에는 INT8로 표기
- **번역:** Gemma 4 E2B
- **평가 자료:** 『이상한 나라의 앨리스』 1장과 한국어·영어 FLEURS 음성
- **FLEURS:** 한·영 병렬 문장 270쌍, 각 방향에서 음성 270개 평가
- **처리 방법:** Silero VAD로 발화 구간을 분리했습니다. 음량이 낮은 일부 FLEURS 영어 음성은 VAD 처리 전에 음량을 보정했습니다.

| 평가 자료 | 방향 | CER ↓ | LaBSE 유사도 |
| --- | --- | ---: | ---: |
| 앨리스 1장 | 한국어 → 영어 | 2.53% | 0.9470 |
| 앨리스 1장 | 영어 → 한국어 | 1.41% | 0.9535 |
| FLEURS | 한국어 → 영어 | 6.41% | 0.9672 |
| FLEURS | 영어 → 한국어 | 3.27% | 0.9892 |

CER은 음성 인식 오류를 나타내며 낮을수록 좋습니다. LaBSE는 기준 번역문과 생성된 번역문의 의미적 유사도를 나타내며, 번역 정확도의 백분율은 아닙니다.

이 결과만으로 다른 언어, 3언어 모드, 음성 출력 품질 또는 모든 소음·발화 환경에서의 성능을 판단할 수는 없습니다.

### 참고 자료

- 「Raspberry Pi 5 기반 오프라인 순차 통역 장치 OMRID의 구현 및 평가」
- 『이상한 나라의 앨리스』 1장
- FLEURS 음성 데이터셋

---

## 10. 라이선스 및 출처

### OMRID 소스 코드

OMRID 소스 코드는 MIT 라이선스로 공개합니다. 자세한 내용은 [LICENSE](LICENSE) 파일을 참고하세요.

### 외부 코드

`supertonic_tts.py`의 일부는 Supertonic 공식 Python 예제와 유사합니다. Supertonic 예제 코드는 모델과 별도로 MIT 라이선스로 제공됩니다.

출처와 라이선스 표시는 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.

### 사용 모델

모델 가중치는 이 저장소에 포함되어 있지 않으며 별도로 준비해야 합니다. 각 모델에는 해당 모델의 라이선스와 사용 조건이 적용됩니다.

- [Silero VAD](https://github.com/snakers4/silero-vad) — MIT 라이선스
- [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) — Apache License 2.0
- [Gemma 4 E2B](https://huggingface.co/lmstudio-community/gemma-4-E2B-it-GGUF) — Apache License 2.0
- [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) — [OpenRAIL-M 라이선스](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE)

각 모델을 사용하기 전에 해당 라이선스와 사용 조건을 확인하세요.
