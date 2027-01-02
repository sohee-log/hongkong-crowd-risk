# Hong Kong Crowd Signal

A source-first research prototype that turns ordered crowd photos into **relative congestion signals** for a virtual, sloped three-zone alley. It includes person detection, frame-to-frame tracking, nine crowd features, explainable grading rules, and a replay dashboard.

> **Research use only.** `research_grade` 0–3 is not an accident probability, a site safety threshold, or a validated operational decision. The virtual geometry and one-second photo interval are assumptions. No Hong Kong field footage or incident labels were used to validate the grade.

## First result without the Mall Dataset

Python 3.11+ is enough for the deterministic synthetic feature demo. From the repository root:

```powershell
python run.py demo --out outputs/demo
```

This writes `outputs/demo/virtual_tracks.csv` and `outputs/demo/virtual_features.jsonl`. The demo tests the coordinate-to-feature path; it does **not** detect people in photos or produce validated risk labels.

## How the model works

```mermaid
flowchart LR
  A["Ordered photos"] --> B["Person boxes + tracks"]
  B --> C["Virtual ground coordinates"]
  C --> D["Nine crowd features"]
  D --> E["Zone reference + interaction rules"]
  E --> F["Relative grade 0–3 or null"]
  F --> G["Replay dashboard"]
```

The [model architecture](docs/model_architecture.md) explains every stage, the exact grade rules, the virtual geometry, and why the current design uses a detector and explicit rules. The current grade is an **unlabeled reference plus rules**; the optional supervised `stage2.py` path has not been trained on field risk labels.

**Grading default: v3.** `proxy-score` now uses absolute density plus flow signals ([details](docs/risk_grade_v3.md)). Add `--rules v2` to reproduce the grade counts saved in this README.

## Reproduce the 400-frame Mall experiment

1. Get the [Mall Dataset from its authors](https://staff.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html). Place its `frames/` directory at `../원본데이터/Mall_Dataset/mall_dataset/frames` relative to this repository. The dashboard exporter currently uses that path and `outputs/mall_torchvision_conf01/`.
2. In PowerShell, create an environment and install this source checkout with its detector dependencies.
3. Download the official TorchVision checkpoint, run detection on frames 801–1200, evaluate the saved tracks, fit the unlabeled reference, score the windows, and export the replay page.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[torchvision_detector]"

New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' -OutFile 'models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth'

.\.venv\Scripts\python.exe run.py torchvision-run --start 801 --end 1200 --confidence 0.1 --out outputs/mall_torchvision_conf01
.\.venv\Scripts\python.exe run.py pixel-evaluate --tracks outputs/mall_torchvision_conf01/torchvision_tracks.csv --start 801 --end 1200 --out outputs/mall_torchvision_conf01/evaluation.json
.\.venv\Scripts\python.exe run.py proxy-fit --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --out outputs/mall_torchvision_conf01/risk_reference.json
.\.venv\Scripts\python.exe run.py proxy-score --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --reference outputs/mall_torchvision_conf01/risk_reference.json --out outputs/mall_torchvision_conf01/research_grades.jsonl
.\.venv\Scripts\python.exe run.py dashboard-export
```

The expected checkpoint SHA-256 is `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`. The `torchvision-run` command accepts `--frames` for another image location, but the current dashboard exporter still expects the default sibling path. CPU inference on 400 frames can take time.

### View the dashboard

Open `dashboard/mall_replay.html` in Chrome after export. It has a top navigation bar, timeline controls, a zone/time heatmap, a trend chart, photo-to-ground mapping, grade evidence, nine feature comparisons, and a quality panel. Alternatively, run `.\.venv\Scripts\python.exe run.py dashboard --port 8765` and open `http://127.0.0.1:8765/`. Opening the dashboard **replays saved inference**; it does not run the detector.

The public repository contains [dashboard source](dashboard/index.html), not the generated Mall replay HTML or its 400 frame images. Those files are rebuilt locally. The dataset authors describe Mall as research-only and non-commercial and request citation in research reports; the images and annotations are not redistributed here.

## Saved results and limits

| Mall frames 801–1200 | TorchVision detector result |
|---|---:|
| Count MAE | 4.56 people/frame |
| Head localization precision / recall at 20 px | 51.0% / 47.3% |
| Zone feature windows | 234 |
| Windows with `partial` tracking quality | 234 |
| Windows with no grade | 27 |

These are results on saved Mall data at confidence 0.1, not Hong Kong field performance. Mall count and head labels were used only for evaluation, not person detection. Virtual distances, densities, and speeds are not measured site values. See the [evaluation](reports/torchvision_evaluation.json), [run summary](reports/torchvision_summary.json), and [dashboard audit](docs/dashboard_audit.md).

## Repository guide and checks

| Path | Contents |
|---|---|
| `src/crowd_risk/` | Detection adapters, tracking, geometry, features, grading, evaluation |
| `dashboard/` | HTML, CSS, JavaScript, and replay export integration |
| `configs/` | Virtual site and field-site template |
| `docs/` | Architecture and dashboard audit |
| `reports/` | Small aggregate evaluation summaries |
| `tests/` | Geometry, feature, and grading checks |

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\verify_dashboard.py  # after dashboard-export; requires Chrome
```

This repository is shared as source; it is not presented as a published Python package. No separate license for this repository's code is currently declared. The Mall Dataset has its own terms at the source linked above.

---

# 한국어 번역 — 홍콩 군중 신호

연속된 군중 사진을 가상 경사 골목의 좌표로 옮겨 **상대 혼잡 신호**를 계산하는 소스 중심 연구용 프로토타입이다. 사람 검출, 프레임 간 추적, 9개 군중 피처, 설명 가능한 등급 규칙, 결과 재생 대시보드를 포함한다.

> **연구용이다.** `research_grade` 0–3은 사고 확률, 현장 안전 기준, 검증된 운영 판단이 아니다. 가상 지형과 사진 간 1초 간격은 가정이다. 홍콩 현장 영상이나 사고 Label로 등급을 검증하지 않았다.

## Mall 데이터 없이 먼저 실행

Python 3.11 이상이면 합성 피처 데모를 실행할 수 있다. 저장소 루트에서 실행한다.

```powershell
python run.py demo --out outputs/demo
```

`outputs/demo/virtual_tracks.csv`와 `outputs/demo/virtual_features.jsonl`가 생성된다. 이 데모는 좌표에서 피처까지의 계산을 확인하며 **사진 속 사람을 검출하거나 검증된 위험 Label을 만들지 않는다.**

## 모델 처리 흐름

```mermaid
flowchart LR
  A["연속 사진"] --> B["Person Box + Track"]
  B --> C["가상 지면 좌표"]
  C --> D["9개 군중 피처"]
  D --> E["구역별 기준 분포 + 결합 규칙"]
  E --> F["상대 등급 0–3 또는 null"]
  F --> G["결과 재생 대시보드"]
```

[모델 아키텍처](docs/model_architecture.md)에 각 단계, 정확한 등급 조건, 가상 지형과 설계 근거를 정리했다. 현재 등급은 **Label 없는 기준 분포와 규칙**으로 만든다. `stage2.py`의 지도학습 경로는 현장 위험 Label로 아직 학습하지 않았다.

**등급 기본값은 v3다.** `proxy-score`는 이제 절대 밀도와 흐름 신호를 함께 쓴다([설명](docs/risk_grade_v3.md)). 이 README에 저장된 등급 수를 재현하려면 `--rules v2`를 붙인다.

## Mall 400장 실험 재현

1. 원저자의 [Mall Dataset](https://staff.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html)을 받아 이 저장소 기준 `../원본데이터/Mall_Dataset/mall_dataset/frames`에 `frames/`를 둔다. 대시보드 생성기는 현재 이 경로와 `outputs/mall_torchvision_conf01/` 결과를 사용한다.
2. PowerShell에서 가상환경과 Person Detector 의존성을 설치한다.
3. 공식 TorchVision 가중치를 받은 뒤 801–1200번 사진을 검출·평가하고, Label 없는 기준 분포를 만든 다음 등급과 재생 화면을 생성한다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[torchvision_detector]"

New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' -OutFile 'models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth'

.\.venv\Scripts\python.exe run.py torchvision-run --start 801 --end 1200 --confidence 0.1 --out outputs/mall_torchvision_conf01
.\.venv\Scripts\python.exe run.py pixel-evaluate --tracks outputs/mall_torchvision_conf01/torchvision_tracks.csv --start 801 --end 1200 --out outputs/mall_torchvision_conf01/evaluation.json
.\.venv\Scripts\python.exe run.py proxy-fit --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --out outputs/mall_torchvision_conf01/risk_reference.json
.\.venv\Scripts\python.exe run.py proxy-score --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --reference outputs/mall_torchvision_conf01/risk_reference.json --out outputs/mall_torchvision_conf01/research_grades.jsonl
.\.venv\Scripts\python.exe run.py dashboard-export
```

가중치의 예상 SHA-256은 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`다. `torchvision-run`에는 다른 사진 폴더를 `--frames`로 전달할 수 있지만 대시보드 생성기는 아직 위 기본 경로를 사용한다. CPU로 400장을 추론하면 시간이 걸릴 수 있다.

### 대시보드 열기

생성 후 Chrome에서 `dashboard/mall_replay.html`을 연다. 상단 메뉴, 타임라인, 구역·시간 히트맵, 추세 그래프, 사진·가상 지도, 등급 근거, 9개 피처 비교, 품질 패널이 있다. 또는 `.\.venv\Scripts\python.exe run.py dashboard --port 8765`를 실행하고 `http://127.0.0.1:8765/`에 접속한다. 화면은 **저장된 결과를 재생**하며 Detector를 다시 실행하지 않는다.

공개 저장소에는 [대시보드 소스](dashboard/index.html)를 올리고 생성된 Mall 재생 HTML과 사진 400장은 포함하지 않는다. 원저자는 Mall을 연구용·비상업용으로 안내하고 연구 보고서에서 인용을 요청한다. 사진과 주석은 이 저장소에서 재배포하지 않는다.

## 저장된 결과와 한계

| Mall 801–1200번 사진 | TorchVision 결과 |
|---|---:|
| 인원 수 MAE | 사진당 4.56명 |
| 20px 기준 Head 위치 Precision / Recall | 51.0% / 47.3% |
| 구역별 피처 Window | 234개 |
| Tracking 품질이 `partial`인 Window | 234개 |
| 등급을 내지 못한 Window | 27개 |

confidence 0.1로 저장한 Mall 실험 결과이며 홍콩 현장 성능이 아니다. Mall 인원·Head 정답은 **평가에만** 사용했다. 가상 거리·밀도·속도를 실측값으로 해석하면 안 된다. [평가](reports/torchvision_evaluation.json), [실행 요약](reports/torchvision_summary.json), [대시보드 진단](docs/dashboard_audit.md)을 참고한다.

## 폴더와 검증

| 경로 | 내용 |
|---|---|
| `src/crowd_risk/` | 검출 연결 코드, 추적, 지형, 피처, 등급, 평가 |
| `dashboard/` | HTML·CSS·JavaScript와 결과 재생 생성 코드 |
| `configs/` | 가상 지형과 현장 Template |
| `docs/` | 모델 아키텍처와 대시보드 진단 |
| `reports/` | 소형 집계 평가 결과 |
| `tests/` | 지형·피처·등급 테스트 |

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\verify_dashboard.py  # dashboard-export 후 실행; Chrome 필요
```

이 저장소는 소스로 공유하며 Python 패키지 레지스트리에 게시됐다고 안내하지 않는다. 이 저장소 코드의 별도 라이선스는 현재 명시하지 않았다. Mall Dataset의 사용 조건은 위 원본 제공처를 따른다.
