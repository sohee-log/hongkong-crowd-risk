# Hong Kong Crowd Signal

Research prototype for estimating **relative crowd congestion signals** from a sequence of images. The pipeline detects people, links detections across frames, maps positions onto a virtual sloped alley, extracts nine crowd features, and assigns a research grade from 0 to 3 using zone-specific reference distributions and explicit interaction rules.

**The grade is not an accident probability or an operational safety threshold.** The geometry and one-second frame interval are assumptions for the prototype. No Hong Kong site footage or incident labels have been used to validate the grades.

## Pipeline

1. **Person detection and tracking:** TorchVision Faster R-CNN MobileNetV3 320 FPN predicts person boxes. The box bottom center approximates a foot position; nearby positions are linked into tracks.
2. **Virtual ground mapping:** A three-zone alley (entrance A, bottleneck B, exit C) maps image positions to width and slope-surface distance. This is a demonstration transform, not camera calibration.
3. **Nine features:** total count, area density, local maximum density, density change rate, mean walking speed, high-density duration, direction distribution, nearest-neighbor distance, and speed variation. Features are calculated in 10-second windows updated every five seconds.
4. **Relative grade:** Each zone gets its own `p20`, `p80`, and `p95` reference values. A documented rule set combines density, flow changes, persistence, and bottleneck context. Missing required features yield no grade.

Architecture and rule details: [model architecture](docs/model_architecture.md). The optional supervised model in `stage2.py` requires future risk labels and is not the current grading method.

## Dashboard

The [dashboard source](dashboard/index.html) uses a top navigation bar, timeline controls, zone summary, congestion heatmap, trend chart, photo and virtual map, grading evidence, nine feature comparisons, and a data-quality panel. `dashboard/app.js` handles playback and SVG rendering; `dashboard/styles.css` contains the visual design.

The generated Mall replay HTML and its 400 photos are **not included** in this public repository. The replay embeds saved session data and refers to Mall frame images. Generate it locally after downloading the dataset and running the pipeline:

```powershell
python run.py dashboard-export
```

Then open `dashboard/mall_replay.html` in Chrome. For the local server, run `python run.py dashboard --port 8765` and visit `http://127.0.0.1:8765/`. The dashboard replays saved results; opening it does not run inference.

## Reproduce the Mall run

Requirements: Python 3.11 or newer, Windows PowerShell for the commands below, and the [Mall Dataset](https://staff.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html). Extract the dataset so its `frames/` directory is at `../원본데이터/Mall_Dataset/mall_dataset/frames` relative to this project, or pass another path with `--frames` and `--data` where supported. The dashboard exporter currently expects the default sibling dataset location and `outputs/mall_torchvision_conf01/`.

The Mall Dataset authors describe it as **research only, non-commercial**, and request citations in research reports. Download it from the original source. Dataset photos and annotations are not redistributed here.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[torchvision_detector]"

# Download the official TorchVision checkpoint to models/.
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest -Uri 'https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth' -OutFile 'models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth'

.\.venv\Scripts\python.exe run.py torchvision-run --start 801 --end 1200 --confidence 0.1 --out outputs/mall_torchvision_conf01
.\.venv\Scripts\python.exe run.py pixel-evaluate --tracks outputs/mall_torchvision_conf01/torchvision_tracks.csv --start 801 --end 1200 --out outputs/mall_torchvision_conf01/evaluation.json
.\.venv\Scripts\python.exe run.py proxy-fit --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --out outputs/mall_torchvision_conf01/risk_reference.json
.\.venv\Scripts\python.exe run.py proxy-score --features outputs/mall_torchvision_conf01/torchvision_features.jsonl --reference outputs/mall_torchvision_conf01/risk_reference.json --out outputs/mall_torchvision_conf01/research_grades.jsonl
.\.venv\Scripts\python.exe run.py dashboard-export
```

The expected checkpoint SHA-256 is `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`. The first model run may take time on CPU. Other detector adapters and the pixel baseline are available in `src/crowd_risk/`.

## Saved evaluation summary

| Measure | TorchVision prototype |
|---|---:|
| Mall evaluation frames | 400 (801–1200) |
| Count MAE | 4.56 people per frame |
| Head localization precision / recall at 20 px | 51.0% / 47.3% |
| Feature windows | 234 |
| Windows with incomplete tracking quality | 234 |
| Windows without a grade | 27 |

See [evaluation](reports/torchvision_evaluation.json), [run summary](reports/torchvision_summary.json), and [dashboard audit](docs/dashboard_audit.md). Ground truth was used for evaluation, not person detection. The virtual distances and speeds must not be interpreted as measured site values.

## Repository map and tests

| Path | Purpose |
|---|---|
| `src/crowd_risk/` | Detection adapters, tracking, geometry, features, grading, evaluation |
| `dashboard/` | Dashboard HTML, CSS, JavaScript, replay exporter integration |
| `configs/` | Virtual alley and field-site template |
| `docs/` | Model design and dashboard audit |
| `reports/` | Small aggregate evaluation summaries |
| `tests/` | Geometry, features, and grading tests |

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\verify_dashboard.py  # after dashboard-export; requires Chrome
```

---

# 한국어 번역

## 프로젝트 개요

연속된 사진에서 **상대적인 군중 혼잡 신호**를 계산하는 연구용 프로토타입이다. 사람 검출, 프레임 간 추적, 가상 경사 골목 좌표 매핑, 9개 군중 피처 추출, 구역별 기준 분포와 명시적인 결합 규칙을 거쳐 연구 등급 0~3을 산출한다.

**등급은 사고 확률이나 현장 안전 기준이 아니다.** 지형과 1초 프레임 간격은 프로토타입을 위한 가정이다. 홍콩 현장 영상이나 사고 Label로 등급을 검증하지 않았다.

## 처리 흐름

1. **사람 검출·추적:** TorchVision Faster R-CNN MobileNetV3 320 FPN으로 Person Box를 예측한다. Box 하단 중앙을 발 위치로 근사하고 인접 프레임의 위치를 연결한다.
2. **가상 지면 매핑:** 사진 속 위치를 A 입구, B 병목, C 출구로 구성된 골목의 폭·경사면 거리 좌표로 옮긴다. 이 변환은 카메라 Calibration이 아닌 데모 설정이다.
3. **9개 피처:** 총 인원, 면적당 밀도, 국부 최대 밀도, 밀도 변화율, 평균 보행 속도, 고밀도 지속 시간, 이동 방향 분포, 최근접 거리, 속도 편차를 계산한다. 10초 Window를 5초마다 갱신한다.
4. **상대 등급:** A/B/C 구역마다 `p20`, `p80`, `p95` 기준값을 따로 구한다. 밀집, 흐름 변화, 지속, 병목 환경을 규칙으로 결합한다. 필수 피처가 없으면 등급을 내지 않는다.

상세 설계와 규칙은 [모델 아키텍처](docs/model_architecture.md)에 있다. `stage2.py`의 지도학습 모델은 향후 위험 Label이 쌓였을 때를 위한 선택 경로이며 현재 등급 산출에는 쓰지 않는다.

## 대시보드

[대시보드 소스](dashboard/index.html)는 상단 메뉴와 타임라인 조작, 구역 요약, 혼잡도 히트맵, 추세 그래프, 사진·가상 지도, 등급 근거, 9개 피처 비교, 데이터 신뢰도 패널로 구성된다. 재생과 SVG 렌더링은 `dashboard/app.js`, 시각 디자인은 `dashboard/styles.css`에 있다.

생성된 Mall 재생 HTML과 사진 400장은 **공개 저장소에 포함하지 않는다**. 재생 HTML에는 저장된 분석 데이터가 들어가고 Mall 사진 파일을 참조한다. 데이터셋을 받은 뒤 파이프라인을 실행하고 `python run.py dashboard-export`로 로컬에서 생성한다. `dashboard/mall_replay.html`을 Chrome으로 열거나 `python run.py dashboard --port 8765`로 로컬 서버를 실행할 수 있다. 화면을 열 때 모델 추론을 다시 실행하지 않는다.

## Mall 실험 재현

Python 3.11 이상과 [Mall Dataset](https://staff.ie.cuhk.edu.hk/~ccloy/downloads_mall_dataset.html)이 필요하다. 위 영어 섹션의 PowerShell 명령을 프로젝트 폴더에서 실행한다. 기본 경로는 프로젝트의 형제 폴더인 `../원본데이터/Mall_Dataset/mall_dataset/frames`다. 다른 위치의 원본은 지원하는 명령에 `--frames` 또는 `--data`를 전달한다. 대시보드 생성기는 현재 이 기본 위치와 `outputs/mall_torchvision_conf01/` 결과를 사용한다.

Mall 원저자는 데이터셋을 **연구 목적·비상업용**으로 안내하고 연구 보고서에 인용을 요청한다. 원본 제공처에서 직접 다운로드해야 하며, 사진과 주석은 이 저장소에서 재배포하지 않는다. 공식 TorchVision 가중치의 예상 SHA-256은 `907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5`다.

## 저장된 평가 요약

Mall 801~1200의 400장을 평가했다. 인원 수 MAE는 **사진당 4.56명**, Head 위치 Precision/Recall은 20px 기준 **51.0%/47.3%**다. 피처 Window 234개 모두 추적 품질이 불완전했고, 27개는 등급을 산출하지 못했다. 정답은 사람 검출이 아니라 평가 단계에서만 사용했다. 자세한 수치는 [평가 결과](reports/torchvision_evaluation.json), [실행 요약](reports/torchvision_summary.json), [대시보드 진단](docs/dashboard_audit.md)에 있다. 가상 거리와 속도를 실측 현장값으로 해석하면 안 된다.

## 폴더와 테스트

`src/crowd_risk/`는 검출·추적·지형·피처·등급·평가 코드, `dashboard/`는 UI, `configs/`는 골목 설정과 현장 Template, `docs/`는 설계 문서, `reports/`는 소형 집계 결과, `tests/`는 핵심 규칙 테스트다. 테스트 명령은 위 영어 섹션에 있다. 대시보드 조작 검증은 HTML 생성 후 Chrome에서 실행한다.
