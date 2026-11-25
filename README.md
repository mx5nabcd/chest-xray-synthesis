# 합성 흉부 X선은 폐렴 분류에 언제 도움이 될까?

소아 흉부 X선으로 Stable Diffusion 1.5의 U-Net을 LoRA 미세조정한 뒤, 생성한 영상을 학습 데이터에 추가해 ResNet-18을 평가했다. 같은 실제 테스트 영상 624장에서 합성 데이터를 추가하자 정상·폐렴 분류의 정확도는 76%에서 83%로 올랐다. 세균성·바이러스성 폐렴까지 구별할 때는 60%에서 57%로 내려갔다.

Young-Joon Yoo, Dong-Gwon Jung, Woong-Sik Kim. *Synthesizing and Evaluating Chest X-Ray Images Using LoRA-Adapted Stable Diffusion: A Study on Task-Dependent Utility*. MICAD 2025, Springer, 2026, pp. 103–112. [출판 논문](https://doi.org/10.1007/978-981-95-7425-4_10)

## 결과

| ResNet-18 분류 과제 | 실제 영상만 학습 | 합성 영상만 학습 | 실제 + 합성 영상 학습 | 합성 영상 추가에 따른 차이 |
| --- | ---: | ---: | ---: | ---: |
| 정상 / 폐렴 | 76% | 64% | 83% | +7%p |
| 정상 / 세균성 폐렴 / 바이러스성 폐렴 | 60% | 54% | 57% | −3%p |

논문 표 2·3과 당시 평가 노트북에 저장된 분류 리포트를 대조한 값이다. 이진 분류에서 정상 영상 234장의 재현율은 0.38에서 0.62로 올랐고, 폐렴 영상 390장의 재현율은 0.99에서 0.96으로 내려갔다. 실험별 체크포인트 번호와 리포트가 남은 셀은 분류 노트북에서 확인할 수 있다. [분류 노트북](notebooks/classification.ipynb)

## 원래 어떤 코드를 썼나

| 단계 | 당시 파일 | 이 저장소에서 볼 수 있는 내용 |
| --- | --- | --- |
| 전처리 | `prepro.ipynb` | 파일명으로 정상·세균성·바이러스성 캡션을 붙여 `image,text` CSV를 만들었다. 원본에는 512×512 크기 변환 셀도 있다. [캡션 작성 코드](notebooks/generation.ipynb) |
| LoRA 학습 | `train_text_to_image_lora.py`, `cmd.txt` | Hugging Face Diffusers 예제를 바탕으로 U-Net attention에 LoRA를 학습하고 체크포인트별 가중치를 저장했다. [학습 스크립트](train_text_to_image_lora.py) |
| 영상 생성 | `test.ipynb` | 저장한 LoRA를 불러와 클래스별 프롬프트로 영상을 생성했다. 기록에는 5,800스텝과 9,000스텝 가중치를 사용한 실행이 함께 있다. [생성 코드와 배치별 설정](notebooks/generation.ipynb) |
| 생성 품질 평가 | `evaluating fid.ipynb`, `evaluating clip.ipynb` | TorchMetrics로 계산한 FID와 CLIP 점수의 입력 경로, 프롬프트, 샘플 선택을 추적했다. [지표 계산 코드](notebooks/quality_metrics.ipynb) |
| 분류기 학습 | `cnn_prepro.ipynb`, `cnn.ipynb` | 전자는 분류용 폴더를 구성하고, 후자는 ImageNet 사전학습 ResNet-18을 미세조정한다. 공개본에는 원본·합성 혼합 데이터의 두 학습 셀을 추렸다. [학습 코드](notebooks/classification.ipynb) |
| 분류 평가 | `cnn_eval.ipynb`, `cnn_eval2.ipynb` | 각각 3종과 2종 분류의 리포트와 혼동행렬을 계산했다. 논문 표에 대응하는 여섯 실험을 골랐다. [평가 코드](notebooks/classification.ipynb) |

## 생성 품질 지표를 읽을 때

- **FID.** 논문에는 실제 624장과 합성 624장을 비교했다고 적혀 있다. 저장된 코드는 실제 영상에서 클래스별로 파일명순 앞 60장씩, 총 180장을 사용했다. 합성 영상은 클래스 폴더 전체를 읽었다. 당시 출력에는 합계 624장이 찍혀 있지만, 현재 보관된 `result1`에는 클래스별 500장이 있다. `result2`의 개수는 당시 출력과 일치한다. 어떤 파일 묶음으로 점수를 얻었는지는 확정하기 어렵다.
- **CLIP.** 논문 표 1의 세 점수와 일치하는 출력이 남은 셀은 세 클래스 모두 실제 `test` 영상을 열어 같은 문장 `A photo of a normal chest xray`로 평가했다. 따라서 이 기록만으로 생성 영상이 각 질환 프롬프트와 얼마나 일치했는지 판단하기 어렵다. [당시 계산 방식](notebooks/quality_metrics.ipynb)

## 실행 자료와 당시 설정

원본 데이터는 Kermany 등의 소아 흉부 X선 데이터다. 논문의 생성 모델 학습 세트는 정상 1,341장, 세균성 폐렴 2,530장, 바이러스성 폐렴 1,345장으로 총 5,216장이다. 연구 당시 만든 합성 영상과 분류용 분할은 별도 실험 자료다. [Kaggle 데이터셋](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

1. **캡션 준비.** 당시 폴더 구조를 보유한 경우 저장소 루트의 `data/chest_xray/train/` 바로 아래에 원래 파일명의 영상을 둔다. Kaggle 배포본은 하위 클래스 폴더가 있으므로 별도 작업 사본에 이 구조를 준비한다. 생성 노트북의 캡션 셀을 실행하면 `artifacts/captions.csv`가 생긴다.
2. **LoRA 학습.** 당시 명령은 `runwayml/stable-diffusion-v1-5`와 데이터셋 `mx5nabcd/lora4`를 지정했다. 이미지 해상도 512, 배치 9, 10에폭, 학습률 0.0001, cosine 스케줄, warmup 0, seed 42, 체크포인트 간격 290스텝을 사용하도록 설정돼 있다. LoRA rank 기본값은 4다. 당시 명령이 반복 지정한 검증 프롬프트는 인자 처리상 마지막 정상 프롬프트 한 개가 적용된다.
3. **생성 및 평가.** 생성 노트북에는 베이스 모델과 클래스별 어댑터 경로가 있다. 새로 학습한 모델을 쓰려면 베이스 모델 경로와 해당 조건의 `adapter`, `weights`를 실제 체크포인트에 맞춘다. 학습 스크립트가 저장하는 기본 파일명은 `pytorch_lora_weights.safetensors`다. 분류 노트북은 원래 번호별 ResNet 가중치를 `modelsave/`에서 찾는다. 새로 학습한 분류기 가중치는 `artifacts/training/`에 저장한다.

다음은 저장소 루트에서 실행하는 PowerShell 예시다. 로컬 CSV와 이미지 폴더를 읽도록 학습 스크립트의 입력부를 수정했다. 명령은 공개 SD 1.5 미러를 사용하고 학습 로그는 로컬에 보관한다. [베이스 모델 카드](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

```powershell
$env:WANDB_MODE = "offline"
accelerate launch train_text_to_image_lora.py `
  --pretrained_model_name_or_path="stable-diffusion-v1-5/stable-diffusion-v1-5" `
  --dataset_name="artifacts/captions.csv" --image_root="data/chest_xray/train" --caption_column="text" `
  --resolution=512 --train_batch_size=9 --num_train_epochs=10 --checkpointing_steps=290 `
  --learning_rate=0.0001 --lr_scheduler="cosine" --lr_warmup_steps=0 --seed=42 `
  --output_dir="artifacts/lora" --validation_prompt="A photo of a normal chest xray" --report_to="wandb"
```

노트북 메타데이터의 Python 버전은 3.10.18이다. 생성·학습 코드는 PyTorch, torchvision, diffusers, transformers, accelerate, peft, datasets, wandb를 사용한다. 캡션·평가에는 pandas, Pillow, NumPy, torchmetrics, torch-fidelity, scikit-learn, matplotlib, seaborn이 쓰인다. 학습 스크립트가 검사하는 diffusers 최소 버전은 `0.33.0.dev0`이다. 당시 전체 패키지 버전과 최종 분류 가중치는 보관 폴더에서 확인되지 않았다. 표의 수치는 당시 저장된 기록이며 이 공개본으로 재학습해 얻은 값은 없다.

학습 스크립트의 원저작자는 Hugging Face Diffusers 팀이다. 공개본에 원래 저작권 고지와 Apache License 2.0 사본을 포함했다. [Diffusers 원본 예제](https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image_lora.py) · [학습 스크립트 라이선스](licenses/Apache-2.0.txt)
