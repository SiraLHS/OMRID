# 🌐 Gemma 4 E2B

![Task](https://img.shields.io/badge/Task-Translation-4A90E2)
![Format](https://img.shields.io/badge/Format-GGUF-8B5CF6)
![Quantization](https://img.shields.io/badge/Quantization-Q4__0-10B981)

**Offline translation model for OMRID**  
**(OMRID를 위한 오프라인 번역 모델)**

Gemma 4 E2B translates recognized speech into the selected language.  
(Gemma 4 E2B는 인식된 음성을 선택한 언어로 번역합니다.)

🔗 **Model source(모델 출처)**  
[google/gemma-4-E2B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)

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
hf download google/gemma-4-E2B-it-qat-q4_0-gguf \
  gemma-4-E2B_q4_0-it.gguf \
  --local-dir models/gemma-4-E2B-it-qat-q4_0-gguf
```

The model file will be saved in this folder.  
(모델 파일은 이 폴더에 저장됩니다.)

---

## 📌 Notes(참고 사항)

- **Internet(인터넷)**  
  An internet connection is required to download the model.  
  (모델을 다운로드할 때는 인터넷 연결이 필요합니다.)

- **File size(파일 크기)**  
  The model file is approximately **3.35 GB**.  
  (모델 파일의 크기는 약 **3.35GB**입니다.)

- **Dependencies(필요 패키지)**  
  Downloading the model does not install all packages required by OMRID.  
  (모델을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.)
