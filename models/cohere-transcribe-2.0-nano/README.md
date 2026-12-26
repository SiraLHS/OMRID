# Cohere Transcribe 2.0 Nano

Download the speech recognition model for OMRID.(OMRID 음성 인식에 사용할 모델을 다운로드합니다.)


Model source / 모델 출처:
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano

## Download(다운로드)

Run the following commands from the OMRID project root.(OMRID 프로젝트의 최상위 폴더에서 다음 명령어를 실행하세요.)


```bash
python3 -m pip install -U huggingface_hub

hf download CohereLabs/cohere-transcribe-2.0-nano \
  --local-dir models/cohere-transcribe-2.0-nano \
  --exclude "README.md"
```

An internet connection is required for the download.(다운로드할 때는 인터넷 연결이 필요합니다.)


The model weights are approximately 912 MB.(모델 가중치 파일의 크기는 약 912MB입니다.)


Installing the model files does not install all packages required by OMRID.(모델 파일을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.)
