# 🎙️ Cohere Transcribe 2.0 Nano

![Task](https://img.shields.io/badge/Task-Speech%20Recognition-4A90E2)
![Languages](https://img.shields.io/badge/Languages-14-8B5CF6)
![Model](https://img.shields.io/badge/Model-450M-10B981)

**Offline speech recognition model for OMRID**  
**(OMRID를 위한 오프라인 음성 인식 모델)**

Cohere Transcribe 2.0 Nano converts speech into text and supports 14 languages.  
(Cohere Transcribe 2.0 Nano는 음성을 텍스트로 변환하며, 14개 언어를 지원합니다.)

🔗 **Model source / 모델 출처**  
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

---

## 📥 Download / 다운로드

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
hf download CohereLabs/cohere-transcribe-2.0-nano \
  --local-dir models/cohere-transcribe-2.0-nano \
  --exclude "README.md"
```

The model files will be saved in this folder.  
(모델 파일은 이 폴더에 저장됩니다.)

---

## 📌 Notes(참고 사항)

- **Internet(인터넷)**  
  An internet connection is required to download the model.  
  (모델을 다운로드할 때는 인터넷 연결이 필요합니다.)

- **File size(파일 크기)**  
  The model weights are approximately **912 MB**.  
  (모델 가중치 파일의 크기는 약 **912MB**입니다.)

- **Dependencies(필요 패키지)**
  Downloading the model does not install all packages required by OMRID.  
  (모델을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.)
  Downloading the model does not install all packages required by OMRID.  
  모델을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.
