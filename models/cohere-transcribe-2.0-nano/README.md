# Gemma 4 E2B

Download the GGUF model for the OMRID translation engine.
　
(OMRID 번역 엔진에 사용할 GGUF 모델을 다운로드합니다.)
　
　
Model source(모델 출처) :
https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf
　
　
## Download(다운로드)
　
Run the following commands from the OMRID project root.
　
(OMRID 프로젝트의 최상위 폴더에서 다음 명령어를 실행하세요.)
　

```bash
python3 -m pip install -U huggingface_hub

hf download google/gemma-4-E2B-it-qat-q4_0-gguf \
  gemma-4-E2B_q4_0-it.gguf \
  --local-dir models/gemma-4-E2B-it-qat-q4_0-gguf
```


An internet connection is required for the download.
　
(다운로드할 때는 인터넷 연결이 필요합니다.)
　
　
The model file is approximately 3.35 GB.
　
(모델 파일의 크기는 약 3.35GB입니다.)
