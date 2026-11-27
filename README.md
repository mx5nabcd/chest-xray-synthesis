# 합성 흉부 X선이 폐렴 분류에 미치는 영향

소아 흉부 X선 5,216장으로 Stable Diffusion 1.5의 U-Net을 LoRA 미세조정하고, 생성한 영상을 ResNet-18 학습에 추가했습니다. 실제 테스트 영상 624장을 고정한 뒤, 합성 데이터의 효과가 폐렴 유무와 폐렴 유형 분류에서 어떻게 달라지는지 비교했습니다.

## 실제 흉부 X선과 합성 예시

| | 정상 | 세균성 폐렴 | 바이러스성 폐렴 |
| --- | :---: | :---: | :---: |
| 실제 | ![실제 정상 흉부 X선](assets/real-normal.jpg) | ![실제 세균성 폐렴 흉부 X선](assets/real-bacteria.jpg) | ![실제 바이러스성 폐렴 흉부 X선](assets/real-virus.jpg) |
| 합성 | ![정상 조건으로 생성한 흉부 X선](assets/synthetic-normal.jpg) | ![세균성 폐렴 조건으로 생성한 흉부 X선](assets/synthetic-bacteria.jpg) | ![바이러스성 폐렴 조건으로 생성한 흉부 X선](assets/synthetic-virus.jpg) |

같은 열에는 같은 범주의 예시를 배치했습니다. 위 행은 Kermany·Zhang·Goldbaum의 공개 데이터에서 발췌해 512×512로 표시한 영상이고, 아래 행은 LoRA를 적용한 Stable Diffusion으로 생성한 영상입니다. [원본 데이터](https://doi.org/10.17632/rscbjbr9sj.2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 분류 결과

동일한 실제 테스트 영상 624장(정상 234장, 세균성 폐렴 242장, 바이러스성 폐렴 148장)에서 ResNet-18을 평가했습니다.

| 분류 과제 | 실제 영상만 학습 | 합성 영상만 학습 | 실제 + 합성 영상 학습 | 실제 영상만 학습한 경우와의 차이 |
| --- | ---: | ---: | ---: | ---: |
| 정상 · 폐렴 | 76% | 64% | **83%** | **+7%p** |
| 정상 · 세균성 폐렴 · 바이러스성 폐렴 | **60%** | 54% | 57% | **−3%p** |

이진 분류에서 합성 영상을 추가하자 정상으로 맞힌 영상은 88장에서 146장으로 늘었고(재현율 0.38 → 0.62), 폐렴으로 맞힌 영상은 387장에서 375장으로 줄었습니다(0.99 → 0.96). 세 범주 분류에서는 같은 방식으로 증강했을 때 정상을 맞힌 영상이 87장에서 59장으로 줄었습니다.

### 학습 조건별 혼동행렬

행은 실제 범주, 열은 예측 범주입니다. 각 칸의 숫자는 해당 영상 수입니다.

| 분류 과제 | 실제 영상만 학습 | 합성 영상만 학습 | 실제 + 합성 영상 학습 |
| --- | :---: | :---: | :---: |
| 정상 · 폐렴 | ![이진 분류, 실제 영상만 학습한 혼동행렬](assets/binary-real-confusion.png) | ![이진 분류, 합성 영상만 학습한 혼동행렬](assets/binary-synthetic-confusion.png) | ![이진 분류, 실제와 합성 영상을 함께 학습한 혼동행렬](assets/binary-mixed-confusion.png) |
| 세 범주 | ![세 범주 분류, 실제 영상만 학습한 혼동행렬](assets/three-class-real-confusion.png) | ![세 범주 분류, 합성 영상만 학습한 혼동행렬](assets/three-class-synthetic-confusion.png) | ![세 범주 분류, 실제와 합성 영상을 함께 학습한 혼동행렬](assets/three-class-mixed-confusion.png) |

정확도 표는 논문에 보고한 수치이며, 혼동행렬은 같은 여섯 조건의 평가 노트북에 저장된 출력입니다. 공개 코드로 새로 학습하려면 아래 절차를 따릅니다.

## 실행 방법

Python 3.10에서 GPU에 맞는 PyTorch와 torchvision을 설치한 뒤 `python -m pip install -r requirements.txt`를 실행합니다. [소아 흉부 X선 데이터셋](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)을 풀고 `train`, `val`, `test`가 `data/chest_xray/` 바로 아래에 오도록 배치합니다.

1. [영상 생성 노트북](notebooks/generation.ipynb)에서 캡션 작성 절을 실행합니다. 원본 파일명으로 세균성·바이러스성 폐렴을 구분하고, 이미지 경로와 캡션을 CSV로 저장합니다.
2. 저장소 루트에서 아래 명령으로 LoRA를 학습합니다. 이어서 같은 노트북의 영상 생성 절에서 클래스와 생성 수를 지정합니다. 생성된 영상은 클래스별로 `artifacts/generated/`에 저장됩니다.
3. [분류 노트북](notebooks/classification.ipynb)에서 분류 과제와 학습 데이터(실제·합성·혼합)를 선택합니다. ImageNet 가중치에서 시작해 ResNet-18을 학습하고, 실제 테스트셋에서 클래스별 정밀도·재현율과 혼동행렬을 확인합니다.

```bash
accelerate launch train_text_to_image_lora.py \
  --pretrained_model_name_or_path stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --dataset_name artifacts/captions.csv --image_root data/chest_xray/train \
  --image_column image --caption_column text \
  --resolution 512 --train_batch_size 9 --num_train_epochs 10 --checkpointing_steps 290 \
  --learning_rate 0.0001 --lr_scheduler cosine --lr_warmup_steps 0 --seed 42 \
  --output_dir artifacts/lora
```

[생성 품질 분석 노트북](notebooks/quality_metrics.ipynb)에는 클래스별 FID와 CLIP 계산 방법이 있습니다. FID의 원 실험에 사용한 전체 이미지 목록은 확인할 수 없고, CLIP은 실제 테스트 영상과 정상 프롬프트의 일치도를 계산했습니다. 위 결론은 실제 테스트셋의 **분류 정확도**를 기준으로 합니다.

**논문** · Young-Joon Yoo, Dong-Gwon Jung, Woong-Sik Kim, *Synthesizing and Evaluating Chest X-Ray Images Using LoRA-Adapted Stable Diffusion: A Study on Task-Dependent Utility*, MICAD 2025. [출판 논문](https://doi.org/10.1007/978-981-95-7425-4_10)

**학습 코드** · Hugging Face Diffusers의 LoRA 학습 예제를 바탕으로 로컬 이미지·캡션 입력을 지원합니다. [Diffusers 예제](https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image_lora.py) · [Apache License 2.0](licenses/Apache-2.0.txt)
