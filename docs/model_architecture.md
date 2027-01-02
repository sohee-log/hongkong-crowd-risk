# Crowd Signal Model Architecture

**Current system:** ordered Mall photos → pretrained person detector → frame-to-frame tracks → virtual ground coordinates → nine crowd features → zone-specific unlabeled reference → explicit interaction rules → `research_grade` 0–3 or `null`.

> The output is a **relative research signal**, not a probability of injury, an incident prediction, or a field safety threshold. The Mall camera geometry, slope, and 1-second frame interval are prototype assumptions.

## System diagram

```mermaid
flowchart TB
  F["Ordered Mall photos<br/>Frames 801–1200; assumed 1 s apart"] --> D["Step 1 · Person detection<br/>TorchVision COCO Faster R-CNN"]
  D --> B["Person boxes + confidence"]
  B --> T["Frame-to-frame matching<br/>Track IDs and quality"]
  G["Virtual alley A → B → C<br/>width, slope, area"] --> M["Virtual camera-to-ground map<br/>(u,v) → (x,y,zone)"]
  T --> M
  M --> X["Step 2 · 10 s windows, 5 s stride<br/>nine features + quality"]
  X --> R["Zone-specific unlabeled reference<br/>p20 / p80 / p95"]
  X --> S["Step 3 · Interaction rules"]
  R --> S
  G --> S
  S --> O["Relative grade 0–3 or null<br/>signals + rule checks + quality"]
  O --> U["Saved-result dashboard"]
  B --> E["Count / head-position evaluation"]
  GT["Mall count and head labels"] --> E
```

Ground-truth labels enter **evaluation only**. They do not supply person positions during the current inference run, fit the reference, or train the current grading rules.

## Step 1 — Detector, tracking, and virtual geometry

**Person detector.** `torchvision_adapter.py` loads the locally stored COCO-pretrained Faster R-CNN MobileNetV3 320 FPN checkpoint. It keeps class-1 person boxes above the selected confidence threshold (0.1 in the saved Mall run). The bottom center of a box approximates the foot point. The top center is used as a head-position proxy for evaluation.

**Tracking.** Consecutive frames are matched by minimum pixel distance using linear assignment. Matches within 80 px keep an ID; matches within 40 px with confidence ≥0.25 are marked `ok`. Weaker matches and low-score detections are `uncertain`. This is short-range association, not a field-validated multi-object tracker. Motion pairs are excluded when they cross zones, have a gap over 2 s, contain uncertain detections, or imply speed over 4 virtual m/s.

**Virtual site.** `configs/mall_virtual_alley.json` defines three 4 m zones on an assumed 8° slope:

| Zone | Width | Surface area | Role |
|---|---:|---:|---|
| A · entrance | 3.0 m | 12.0 m² | Upstream flow |
| B · bottleneck | 1.6 m | 6.4 m² | Width contraction |
| C · exit | 2.5 m | 10.0 m² | Downstream expansion |

```mermaid
flowchart LR
  A["A · entrance<br/>3.0 m wide"] --> B["B · bottleneck<br/>1.6 m wide"] --> C["C · exit<br/>2.5 m wide"]
```

The along-slope coordinate `y` runs from 0 to 12 m. The conceptual height is `z = y × sin(8°)`; height is not a separate scored feature. For a 640 × 480 image, the demonstration transform is:

```text
q = 1 - v / 480
y = 12q / [1 + 0.25(1 - q)]
x = (u / 640 - 0.5) × zone_width(y)
```

The perspective strength 0.25 was chosen to distribute detections across all three virtual zones; it was **not measured from Mall or Hong Kong**. Every distance, speed, and density produced from this transform is in assumed virtual units. `geometry.py` validates non-overlapping rectangular zones and the declared areas; `demo_only` marks the synthetic mapping.

## Step 2 — Nine features

`features.py` calculates one row per zone and 10-second window, updated every 5 seconds. Snapshots supply counts and spacing; accepted track pairs supply motion. `feature_quality` records missing or unreliable inputs.

| ID | Feature | Implemented calculation |
|---:|---|---|
| 7 | Total people | Count in the full mapped alley; zone count is also retained |
| 8 | Area density | Zone count ÷ zone area |
| 9 | Local peak density | Maximum people in any 1 m × 1 m square fully inside the zone |
| 10 | Density change rate | Current minus approximately 10-second-earlier zone density, divided by elapsed time |
| 13 | Mean walking speed | Mean of accepted per-track speeds in the zone |
| 18 | High-density duration | Continuous time with local peak density at or above configured `rho_high` |
| 15 | Direction distribution | Shares of up, down, and cross movement among tracks with sufficient motion |
| 19 | Crowd spacing | 10th percentile of each person's nearest-neighbor distance in the current zone snapshot |
| 14 | Speed variation | Population standard deviation of per-track speeds |

The saved run uses `rho_high = 3.0` in virtual people/m². It is a feature setting, **not an established safety limit**. No tracks means speed and direction can be missing. A short nearest-neighbor distance can reflect mapping or detection error, so the quality panel must accompany the number.

## Step 3 — Unlabeled reference and relative grade

> **The default is now v3** (absolute density base + flow signals): see [risk_grade_v3.md](risk_grade_v3.md). This section describes v2, still available with `proxy-score --rules v2`. The saved counts below are v2 results.

`risk_proxy.py` fits separate `p20`, `p80`, and `p95` values for A, B, and C from the early windows. In the saved run the reference ends at 202.5 s and contains 39 windows per zone. It checks that feature definitions match and requires enough valid values before scoring.

The rule combines signals rather than adding feature values:

| Signal | Condition |
|---|---|
| Crowded | Density ≥ zone p80 **and** (local peak ≥ p80 **or** total count ≥ p80) |
| Severe local crowding | Density ≥ p95 **and** local peak ≥ p95 |
| Buildup | Positive density change ≥ p80 |
| Slow / close / sustained | Speed ≤ p20 / spacing ≤ p20 / positive duration ≥ p80 |
| Counterflow | Opposing share ≥0.20 and > zone p95, only when that p95 is below 0.50 |
| Uneven speed | Speed variation ≥ p80 |
| Bottleneck | Upstream width ÷ current width ≥1.2 |

A disturbance is one of buildup, slow, close, sustained, counterflow, or uneven speed. Grades are assigned by these implemented conditions:

| Grade | Rule |
|---:|---|
| 0 | No higher-grade rule is met |
| 1 | Crowded, or buildup together with a high local peak |
| 2 | Crowded + at least two disturbances + bottleneck; without a bottleneck, at least three disturbances; **or** severe local crowding in a bottleneck |
| 3 | Severe local crowding + bottleneck + sustained density + at least two of slow, close, buildup, counterflow, uneven speed |
| `null` | Required feature missing, unmatched feature definition, or inadequate zone reference |

The highest satisfied rule wins. Slope is retained as context but does not increase the grade because all three virtual zones have the same slope. A zone whose counterflow reference is already at the possible 50% ceiling cannot use that signal. The output includes active signals, geometry context, rule checks, `feature_quality`, and `operational_valid = false`.

**Why these choices:** A person detector provides positions needed for speed, direction, and spacing; a density-only model cannot provide those individual tracks. Zone-specific references reflect different widths and baseline flows. Explicit rules remain inspectable while incident labels are unavailable. The [HSE crowd-monitoring guidance](https://www.hse.gov.uk/Event-Safety/crowd-management-monitoring.htm) supports observing overall counts, local concentration, flow, and bottlenecks together; it does **not** validate these quantiles or grade boundaries as safety limits.

## Evidence and next validation

The saved TorchVision run covers Mall frames 801–1200: count MAE **4.56 people/frame**, head-position precision/recall **51.0% / 47.3% at 20 px**, and **234** zone windows. All 234 have `partial` tracking quality. Grade counts are 0:152, 1:33, 2:20, 3:2, `null`:27. See [run summary](../reports/torchvision_summary.json) and [dashboard audit](dashboard_audit.md). These are detector and prototype results, not measured safety performance.

The [dashboard source](../dashboard/index.html) replays saved outputs and shows zone/time changes, evidence, and quality. The generated Mall HTML and photos stay local; the [README](../README.md) gives the reproduction commands.

For a Hong Kong field trial: measure the site's width and slope; capture multiple views; calibrate each camera to ground points; record real timestamps; evaluate detection and tracking on site images; collect incident, near-miss, and expert-review labels; then test calibration, false alarms, and missed events. `stage2.py` contains an optional supervised comparison path for when labels exist. It is **not** the current grading model.

---

# 한국어 번역 — 군중 신호 모델 아키텍처

**현재 구조:** Mall 연속 사진 → pretrained Person Detector → 프레임 간 Track → 가상 지면 좌표 → 9개 군중 피처 → 구역별 Label 없는 기준 분포 → 명시적 결합 규칙 → `research_grade` 0–3 또는 `null`.

> 출력은 **상대적인 연구용 신호**다. 부상 확률, 사고 예측, 현장 안전 기준이 아니다. Mall 카메라 지형, 경사, 1초 프레임 간격은 프로토타입 가정이다.

## 전체 구조도

```mermaid
flowchart TB
  F["Mall 연속 사진<br/>801–1200번; 1초 간격 가정"] --> D["STEP 1 · 사람 검출<br/>TorchVision COCO Faster R-CNN"]
  D --> B["Person Box + confidence"]
  B --> T["프레임 간 연결<br/>Track ID + 품질"]
  G["가상 골목 A → B → C<br/>폭·경사·면적"] --> M["가상 카메라-지면 매핑<br/>(u,v) → (x,y,구역)"]
  T --> M
  M --> X["STEP 2 · 10초 Window / 5초 갱신<br/>9개 피처 + 품질"]
  X --> R["구역별 Label 없는 기준 분포<br/>p20 / p80 / p95"]
  X --> S["STEP 3 · 피처 결합 규칙"]
  R --> S
  G --> S
  S --> O["상대 등급 0–3 또는 null<br/>신호 + 규칙 충족 + 품질"]
  O --> U["저장 결과 재생 대시보드"]
  B --> E["인원·Head 위치 평가"]
  GT["Mall 인원·Head 정답"] --> E
```

정답 Label은 **평가에만** 들어간다. 현재 추론의 사람 위치, 기준 분포 적합, 등급 규칙 학습에 사용하지 않는다.

## STEP 1 — 검출·추적·가상 지형

**Person Detector:** `torchvision_adapter.py`가 로컬의 COCO pretrained Faster R-CNN MobileNetV3 320 FPN 가중치를 읽는다. 저장된 Mall 실험에서는 confidence 0.1 이상인 Person Box를 남긴다. Box 하단 중앙은 발 위치 근사, 상단 중앙은 평가용 Head 위치 근사다.

**Tracking:** 연속 프레임의 위치를 pixel 거리 기반 선형 할당으로 연결한다. 80px 이내면 Track ID를 유지하고, 40px 이내·confidence 0.25 이상이면 `ok`, 그 외 약한 연결은 `uncertain`으로 표시한다. 이는 짧은 구간의 연결이며 현장 검증된 추적 모델이 아니다. 구역 경계 통과, 2초 초과 간격, 불확실한 검출, 가상 속도 4m/s 초과의 이동 쌍은 속도 계산에서 제외한다.

**가상 골목:** `configs/mall_virtual_alley.json`은 8° 경사 위에 길이 4m인 세 구역을 정의한다.

| 구역 | 폭 | 경사면 면적 | 역할 |
|---|---:|---:|---|
| A · 입구 | 3.0m | 12.0m² | 상류 유입 |
| B · 병목 | 1.6m | 6.4m² | 폭 감소 |
| C · 출구 | 2.5m | 10.0m² | 하류 확장 |

```mermaid
flowchart LR
  A["A · 입구<br/>폭 3.0m"] --> B["B · 병목<br/>폭 1.6m"] --> C["C · 출구<br/>폭 2.5m"]
```

경사면 좌표 `y`는 0–12m다. 개념상 높이는 `z = y × sin(8°)`지만, 높이를 별도 등급 피처로 쓰지 않는다. 640×480 사진의 데모 변환식은 다음과 같다.

```text
q = 1 - v / 480
y = 12q / [1 + 0.25(1 - q)]
x = (u / 640 - 0.5) × zone_width(y)
```

원근 강도 0.25는 검출 인원을 세 가상 구역에 나누기 위해 정했다. **Mall이나 홍콩에서 측정한 값이 아니다.** 이 좌표에서 계산한 거리·속도·밀도는 모두 가상 단위다. `geometry.py`는 구역의 겹침과 면적을 검사하고, `demo_only`로 합성 매핑을 표시한다.

## STEP 2 — 9개 피처

`features.py`는 구역별 10초 Window를 5초마다 갱신한다. 한 시점의 위치에서 인원·거리, 유효한 Track 쌍에서 이동 정보를 만든다. `feature_quality`에 결측과 불확실성을 기록한다.

| 번호 | 피처 | 구현된 계산 |
|---:|---|---|
| 7 | 총 인구 수 | 가상 골목 전체 인원; 구역별 인원도 보관 |
| 8 | 면적당 밀도 | 구역 인원 ÷ 구역 면적 |
| 9 | 국부 최대 밀도 | 구역 안에 완전히 들어가는 1m×1m 정사각형의 최대 인원 |
| 10 | 밀도 변화율 | 현재 밀도와 약 10초 전 밀도의 차이 ÷ 실제 경과 시간 |
| 13 | 평균 보행 속도 | 구역 내 유효한 Track별 속도의 평균 |
| 18 | 고밀도 지속 시간 | 국부 최대 밀도가 설정값 `rho_high` 이상인 연속 시간 |
| 15 | 이동 방향 분포 | 충분히 움직인 Track의 상행·하행·가로 이동 비율 |
| 19 | 군중 간 거리 | 현재 구역에서 개인별 최근접 거리의 하위 10% |
| 14 | 속도 편차 | Track별 속도의 모표준편차 |

저장된 실험의 `rho_high = 3.0`은 가상 명/㎡ 기준의 **피처 설정값**이며 검증된 안전 한계가 아니다. Track이 없으면 속도·방향은 결측일 수 있다. 짧은 최근접 거리는 매핑 또는 검출 오류일 수도 있어 품질 정보와 함께 봐야 한다.

## STEP 3 — Label 없는 기준 분포와 상대 등급

> **현재 기본값은 v3**(절대 밀도 기본 등급 + 흐름 신호)이며 [risk_grade_v3.md](risk_grade_v3.md)에 설명했다. 이 절은 v2 설명이고 `proxy-score --rules v2`로 계속 쓸 수 있다. 아래 저장된 등급 분포도 v2 결과다.

`risk_proxy.py`는 초기 Window에서 A/B/C 각각의 `p20`, `p80`, `p95`를 적합한다. 저장된 실험은 202.5초까지를 기준 구간으로 사용했고 구역당 39개 Window가 있다. 피처 정의 일치를 검사하고 유효값이 부족하면 등급을 내지 않는다.

피처값을 단순 합산하지 않고 아래 신호를 결합한다.

| 신호 | 조건 |
|---|---|
| 밀집 | 밀도 ≥ 구역 p80 **그리고** (국부 최대 ≥ p80 **또는** 총인원 ≥ p80) |
| 심한 국부 밀집 | 밀도 ≥ p95 **그리고** 국부 최대 ≥ p95 |
| 축적 | 밀도 변화율 >0 이면서 ≥ p80 |
| 느린 흐름 / 짧은 거리 / 지속 | 속도 ≤ p20 / 최근접 거리 ≤ p20 / 양의 지속 시간 ≥ p80 |
| 역방향 흐름 | 역방향 비율 ≥0.20, 구역 p95 초과, 그 p95가 0.50 미만일 때만 |
| 속도 불균일 | 속도 편차 ≥ p80 |
| 병목 | 상류 폭 ÷ 현재 폭 ≥1.2 |

교란 신호는 축적, 느린 흐름, 짧은 거리, 지속, 역방향 흐름, 속도 불균일 중 하나다. 실제 구현 규칙은 다음과 같다.

| 등급 | 조건 |
|---:|---|
| 0 | 상위 등급 조건이 성립하지 않음 |
| 1 | 밀집, 또는 축적과 높은 국부 최대 밀도가 함께 발생 |
| 2 | 밀집 + 교란 2개 이상 + 병목; 병목이 없으면 교란 3개 이상. **또는** 병목에서 심한 국부 밀집 |
| 3 | 심한 국부 밀집 + 병목 + 지속 + 느린 흐름·짧은 거리·축적·역방향 흐름·속도 불균일 중 2개 이상 |
| `null` | 필수 피처 결측, 피처 정의 불일치, 구역 기준값 부족 |

충족한 조건 중 가장 높은 등급을 낸다. 경사는 세 구역이 동일하므로 설명 정보로 남기되 등급을 높이지 않는다. 역방향 비율의 구역 p95가 가능한 상한 50%이면 이 신호를 쓰지 않는다. 출력에는 감지 신호, 지형 정보, 규칙별 충족 여부, `feature_quality`, `operational_valid = false`가 포함된다.

**선택 근거:** 사람별 위치가 있어야 속도·방향·거리 계산이 가능하므로 Person Detector를 쓴다. Density-only 모델은 개인 Track을 만들지 못한다. 구역별 기준 분포는 폭과 기본 흐름 차이를 반영한다. 사고 Label이 없는 현재 단계에서는 명시적인 규칙이 판단 근거를 추적하기 쉽다. [HSE 군중 모니터링 안내](https://www.hse.gov.uk/Event-Safety/crowd-management-monitoring.htm)는 전체 인원, 국부 집중, 흐름, 병목을 함께 보도록 권고한다. **이 문서가 여기의 분위수나 등급 경계를 안전 기준으로 검증한 것은 아니다.**

## 평가 결과와 현장 적용 조건

저장된 TorchVision 결과는 Mall 801–1200번 400장이다. Count MAE **4.56명/장**, Head 위치 Precision/Recall **20px 기준 51.0%/47.3%**, 구역별 Window **234개**다. 234개 모두 Tracking 품질이 `partial`이다. 등급 분포는 0:152, 1:33, 2:20, 3:2, `null`:27이다. [실행 요약](../reports/torchvision_summary.json)과 [대시보드 진단](dashboard_audit.md)을 참고한다. 이는 Detector와 프로토타입 결과이지 실제 안전 성능이 아니다.

[대시보드 소스](../dashboard/index.html)는 저장된 결과의 구역·시간 변화, 근거, 품질을 재생한다. Mall 재생 HTML과 사진은 로컬에만 두며, 재현 명령은 [README](../README.md)에 있다.

홍콩 현장에서는 실측 폭·경사, 다방향 촬영, 지면 기준점에 따른 카메라 Calibration, 실제 시간 간격을 확보해야 한다. 현장 사진에서 검출·Tracking을 다시 평가하고 사고·근접사고·전문가 판정 Label을 수집해 오경보와 놓친 사례를 검증해야 한다. `stage2.py`의 지도학습 모델은 Label이 있을 때 비교 가능한 선택 경로이며 **현재 등급 모델은 아니다**.
