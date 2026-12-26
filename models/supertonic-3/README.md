# Supertonic 3

Download the text-to-speech model for OMRID.(OMRID 음성 합성에 사용할 모델을 다운로드합니다.)

Model source / 모델 출처:
https://huggingface.co/Supertone/supertonic-3

## Download(다운로드)

Run the following commands from the OMRID project root.(OMRID 프로젝트의 최상위 폴더에서 다음 명령어를 실행하세요.)


```bash
python3 -m pip install -U huggingface_hub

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

An internet connection is required for the download.(다운로드할 때는 인터넷 연결이 필요합니다.)


The command downloads the ONNX files and M4/F4 voice styles used by OMRID.(이 명령어는 OMRID에서 사용하는 ONNX 파일과 M4/F4 음성을 다운로드합니다.)


Installing the model files does not install all packages required by OMRID.(모델 파일을 다운로드해도 OMRID에 필요한 패키지가 모두 설치되는 것은 아닙니다.)
