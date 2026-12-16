# SMTrack: State-Aware Mamba for Efficient Temporal Modeling in Visual Tracking

**Mamba 기반 시공간 상태 모델링을 활용한 단일 객체 추적(Single Object Tracking) 연구**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Task](https://img.shields.io/badge/Task-Visual%20Tracking-blue) ![Dataset](https://img.shields.io/badge/Dataset-GOT--10k-green)

Research prototype · Seunghyun Yoon (윤승현)

## 1. Research Overview

SMTrack은 초기 프레임에서 지정한 객체를 후속 프레임에서도 지속적으로 추적하기 위한 연구입니다. 객체 이동, 외형 변화, 복잡한 배경 및 프레임 간 정보 단절로 발생하는 추적 오류를 완화하기 위해 대상 중심의 의미적 특징 정제와 hidden state 기반 시간 모델링을 결합합니다.

### Key Contributions

- **Template-guided semantic modeling:** 템플릿의 대상 특징을 기준으로 search token을 정제하는 TGSN 설계.
- **State-aware temporal modeling:** 이전 hidden state와 현재 특징을 함께 처리하는 SASM backbone 설계.
- **Spatial and instance refinement:** SA-ASSM 및 AIR를 이용한 대상 관련 특징 정제 실험.
- **Tracking reliability:** confidence, 위치 및 크기 변화에 따른 추적 갱신 정책 구현과 실패 사례 분석.
- **Recovery exploration:** 정상 위치 예측 외에 별도 복구 후보를 산출하는 Recovery Head 구현.
- **Evaluation pipeline:** GOT-10k 데이터 처리, 학습, 순차 추론, IoU 평가 및 결과 시각화.

## 2. Model Architecture

```mermaid
flowchart LR
 T[Target template] --> P[Patch embedding]
 S[Search region] --> P
 P --> G[TGSN]
 G --> B[SASM backbone]
 H[Previous hidden state] --> B
 B --> N[Next hidden state]
 B --> R[SA-ASSM optional]
 R --> A[AIR optional]
 A --> O[Box head]
 O --> Y[Bounding box and score]
 A -.-> C[Recovery head prototype]
```

<p align="center"><img src="assets/architecture.png" width="100%" alt="Original SMTrack research architecture"></p>

*Figure 1. 전체 연구 아키텍처.*

| Module | Description | Implementation |
|---|---|---|
| Patch Embedding | Template 및 search 이미지를 토큰으로 변환 | [patch_embed.py](models/patch_embed.py) |
| TGSN | 대상 의미 기반 search token 정제 | [tgsn.py](models/tgsn.py) |
| SASM Backbone | 프레임 간 hidden state 기반 특징 모델링 | [sasm_backbone.py](models/sasm_backbone.py) |
| SA-ASSM | 공간·시간 prior를 고려한 토큰 관계 정제 설계 | [sa_assm.py](models/sa_assm.py) |
| AIR | 대상 prior 및 prototype 방향 기반 특징 회복 | [air.py](models/air.py) |
| Box Head | Bounding box 및 tracking score 예측 | [box_head.py](models/box_head.py) |
| Recovery Head | 별도 복구 후보 box 및 score 산출 | [recovery_head.py](models/recovery_head.py) |

### 2.1. TGSN — Template-Guided Semantic Neighboring

<img width="5702" height="3728" alt="그림1" src="https://github.com/user-attachments/assets/a28fef70-d6b6-45f2-88b4-94620b645cd0" />



템플릿 토큰의 평균으로 대상 prototype을 구성하고, search token과의 유사도를 이용해 semantic gate를 산출합니다. 대상 관련 토큰에 상대적으로 큰 잔차 갱신을 부여하는 방식.

발표 자료의 개념식:

$$P_t = \frac{1}{N_t}\sum_{i=1}^{N_t}t_i$$

$$g_i = \sigma\left(\frac{q_i^T k}{\sqrt d}\right), \qquad s_i' = s_i + g_i\odot s_i$$

현재 코드에서는 정규화된 mean 또는 masked-mean prototype, cosine-style similarity, sigmoid gate 및 학습 가능한 residual transform을 사용합니다.

$$s_i' = s_i + \gamma g_i\phi(\mathrm{LN}(s_i))$$

### 2.2. SASM — State-Aware Temporal Modeling

정제된 search token을 여러 SASM block에 통과시키며 이전 hidden state를 현재 프레임 처리에 사용하고 다음 상태를 출력합니다. 대상 및 배경 routing, prototype alignment와 residual anchor 등의 특징 갱신 기법도 포함합니다. 효율적인 시간 모델링은 연구 목표이며 FPS, FLOPs 및 메모리 비교는 별도 검증이 필요합니다.

### 2.3. SA-ASSM & AIR

SA-ASSM(Spatial-Aware ASSM)은 토큰 관계 및 공간·시간 prior 기반 정제를 목적으로 설계되었습니다. AIR(Adaptive Instance Recovery)는 대상 prior와 prototype 방향을 이용해 추적 특징을 정제합니다. Box Head는 최종 특징을 이용하여 정규화된 위치와 score logit을 예측합니다.

**Implementation note:** 현재 `configs/default.py`에서는 TGSN이 활성화되고 SA-ASSM 및 AIR는 비활성화됩니다. 전체 연구 구조와 기본 실행 설정을 구분합니다.

## 3. Experimental Results

### Selected qualitative examples


<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/bfd9c3d2-1739-45fd-bd7e-f1227e451afe" />
<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/fbe60e40-84cf-4042-8faa-dc2a88535fad" />

*Figure 3.실제 선박 추적 예시.

<details><summary>전체 실험 사례 보기</summary>

![Original experimental overview](assets/experiment_overview.png)

<table><tr><td><img src="assets/tracking_03.png"></td><td><img src="assets/tracking_04.png"></td></tr><tr><td><img src="assets/tracking_05.png"></td><td><img src="assets/tracking_06.png"></td></tr></table>

</details>

### Reported IoU

| Presentation case | IoU |
|---|---:|
| Case 1 (left) | 0.5923 |
| Case 2 (middle) | 0.7878 |
| Case 3 (right) | 0.6983 |


### Evaluation Protocol

GOT-10k validation sequence를 순차 추론하며 ground-truth box와의 IoU를 계산합니다. [평가 코드](tools/eval_tracking_metrics.py) 및 [시퀀스별 JSON 결과](results/eval_val/results)는 다음 지표를 기록합니다.

| Metric | Definition |
|---|---|
| AO | Average Overlap: 평균 IoU |
| SR@0.5 | IoU ≥ 0.5인 프레임 비율 |
| SR@0.75 | IoU ≥ 0.75인 프레임 비율 |
| Confidence | 모델 score 및 정책 적용 후 confidence |

## 4. Failure Analysis & Recovery Design

![Failure analysis](assets/failure_analysis.png)

*Figure 4. 발표 자료 5페이지의 추적 실패 분석.*

객체 위치를 놓치면 제한된 search region 안에서 다시 찾기 어려운 문제를 확인했습니다. 추론 정책에서는 confidence, 위치 이동량, 크기 변화 등을 확인해 box 갱신 강도를 조절하거나 보류합니다.

![Recovery architecture](assets/recovery.png)

*Figure 5. 발표 자료 6페이지의 Recovery Head 설계.*

Recovery Head는 LayerNorm, token mean pooling 및 MLP를 사용해 별도 후보 box와 score를 산출하는 경량 모듈

## 5. Model & Dataset Configuration

| Parameter | Default configuration |
|---|---|
| Dataset | GOT-10k |
| Template / Search resolution | 128 × 128 / 256 × 256 |
| Patch size | 16 |
| Embedding dimension | 256 |
| SASM blocks | 6 |
| Template frames | 4 |
| Sequence length | 5 |
| Samples per epoch | 20,000 (configuration) |

Source: [configs/default.py](configs/default.py).

## 6. Repository Structure

```text
smtrack_v2/
├── assets/        # README figures
├── configs/       # Experiment configuration
├── datasets/      # Sequence sampling and transforms
├── models/        # Tracking architecture and modules
├── losses/        # Tracking losses
├── tools/         # Training, inference and evaluation
├── tests/         # Module and model tests
├── results/       # Saved evaluation results
└── README.md
```

## 7. Getting Started

```bash
git clone https://github.com/degull/smtrack_v2.git
cd smtrack_v2
```

Python/PyTorch 환경, GOT-10k 데이터셋 및 학습 checkpoint를 준비합니다. `configs/default.py`의 로컬 Windows 경로를 실제 환경에 맞게 변경해야 합니다.

| Script | Purpose |
|---|---|
| [train.py](tools/train.py) | 모델 학습 |
| [train_stage2.py](tools/train_stage2.py) | 단계별 학습 실험 |
| [resume_train.py](tools/resume_train.py) | 학습 재개 |
| [infer.py](tools/infer.py) | 시퀀스 추론 및 시각화 |
| [eval_tracking_metrics.py](tools/eval_tracking_metrics.py) | AO/SR 평가 |

```bash
python tools/infer.py --checkpoint PATH_TO_CHECKPOINT --sequence_dir PATH_TO_SEQUENCE --output_dir results/inference --save_video --save_debug_json
```

추론 스크립트는 영상 프레임 및 `groundtruth.txt`를 이용해 초기 위치를 설정하고 예측 좌표와 시각화 결과를 저장합니다.

## 8. Potential Applications

시공간 특징 모델링과 상태 기반 객체 추적은 로봇 비전, 자율주행 인지 및 이동 객체 모니터링 등 연속 영상 분석 분야로 확장할 수 있습니다. 적용 환경에 맞는 데이터와 실시간성·강건성 검증이 필요합니다.

---

**Author:** Seunghyun Yoon (윤승현)  
**Research area:** Computer Vision · Visual Tracking · Temporal Modeling · AI
