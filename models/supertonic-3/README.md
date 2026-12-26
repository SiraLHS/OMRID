# 🔊 Supertonic 3

![Task](https://img.shields.io/badge/Task-Text--to--Speech-4A90E2)
![Runtime](https://img.shields.io/badge/Runtime-ONNX-8B5CF6)
![Voices](https://img.shields.io/badge/Voices-M4%20%7C%20F4-10B981)

**Offline text-to-speech model for OMRID**  
**(OMRID를 위한 오프라인 음성 합성 모델)**

Supertonic 3 converts translated text into speech.  
(Supertonic 3는 번역된 텍스트를 음성으로 변환합니다.)

🔗 **Model source(모델 출처)**  
[Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3)

---

## 📥 Download(다운로드)

Run the following commands from the **OMRID project root**.  
(다음 명령어는 **OMRID 프로젝트 최상위 폴더**에서 실행하세요.)

### 1. Install Hugging Face Hub(Hugging Face Hub 설치)

```bash
python3 -m pip install -U huggingface_hub
```

If already installed, you can skip this step.  
(이미 설치되어 있다면 이 단계를 건너뛰어도 됩니다.)

### 2. Download the model(모델 다운로드)

```bash
hf download Supertone/supertonic-3 \
  onnx/tts.json \
  onnx/unicode_indexer.json \
  onnx/duration_predictor.onnx \
  onnx/text_encoder.onnx \
  onnx/vector_estimator.onnx \
  onnx/vocoder.onnx \
  voice_styles/M4.json \
  voice_styles/F4.json \
  --local-dir models/supertonic-3
```

The model files will be saved in this folder.  
(모델 파일은 이 폴더에 저장됩니다.)

---

## 📌 Notes(참고 사항)

- **Internet(인터넷)**  
  An internet connection is required to download the model.  
  (모델을 다운로드할 때는 인터넷 연결이 필요합니다.)

- **Voice styles(음성 스타일)**  
  OMRID uses the **M4** and **F4** voice styles.  
  (OMRID는 **M4**와 **F4** 음성 스타일을 사용합니다.)

- **Dependencies(필요 패키지)**  
  Downloading the model does not install all packages required by OMRID.  
  (모델을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.)
