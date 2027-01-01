# 군중 위험 신호 모델 아키텍처 — 프로토타입

**핵심:** 연속 사진에서 사람 위치를 예측하고 → 가상 골목의 경사면 좌표로 옮겨 → 9개 군중 피처를 계산하고 → Label 없이 만든 초기 기준 분포와 **피처 간 조건**으로 구역별 `research_grade 0~3`을 낸다. 이 등급은 실제 안전 위험 확률이 아니다.

```text
가상 골목 A·B·C + 가상 카메라 매핑
Mall JPEG 연속 Frame → Person Detector → 사람 위치 → Frame 간 Tracking
사람 위치 → 원근 가정 + 경사면 좌표 (x, y) → 구역별 9개 피처
피처의 Label 없는 기준 분포 + 병목·경사·흐름의 복합 조건 → research_grade 0~3
```

## 1. 지형·좌표계

| 구역 | 경사면 길이 | 폭 | 면적 | 경사 | 관계 |
|---|---:|---:|---:|---:|---|
| A 입구 | 4 m | 3.0 m | 12.0 ㎡ | 8° | B로 유입 |
| B 병목 | 4 m | 1.6 m | 6.4 ㎡ | 8° | A보다 좁음 |
| C 출구 | 4 m | 2.5 m | 10.0 ㎡ | 8° | B보다 넓음 |

- `x`: 골목 폭 방향. `y`: 입구→출구 **경사면을 따라 잰 거리** 0~12 m. 높이는 `z=y·sin(8°)`로 정의한다.
- Mall 사진의 사람 위치 `(u,v)`는 [가상 카메라 설정](../configs/mall_virtual_alley.json)으로 `(x,y)`에 옮긴다. 사진 위쪽으로 갈수록 같은 픽셀 차이가 더 큰 경사면 거리로 바뀌는 **가상 원근 보정**을 넣었다.
- 현재 원근 강도 `0.25`, 사진 간격 `1초`, 경사 `8°`는 **프로토타입 가정**이다. 기존 `1.5`는 C에 검출 인원이 거의 배정되지 않아 낮췄다. `x`는 해당 구역 폭으로 스케일한다. Mall 카메라의 실제 Calibration이나 Mall의 실제 지형을 복원한 값이 아니다. 계산된 속도·밀도·거리는 이 가상 좌표계의 수치다.
- 홍콩 적용 시 가상 설정을 **다방향 촬영·실측 지형, 지면 기준점, 실제 카메라 Calibration**으로 교체한다. 영상 속 발 위치를 지면 좌표로 매핑한다.

## 2. 연속 사진 → 사람 위치 → 피처

**현재 Detector:** [TorchVision Faster R-CNN MobileNetV3 320 FPN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html)의 COCO pretrained Person Box. Box 하단 중앙을 발 위치의 1차 근사로 두고, 프레임 간 연결해 Track ID를 만든다. [실행 코드](../src/crowd_risk/torchvision_adapter.py)와 [프로젝트 README](../README.md)에 실행 방법이 있다. Mall의 정답은 **Head 점·인원 수**라서 Box Detector fine-tuning에는 사람 전체 Box를 일부 추가로 표시·검토해야 한다.

**Mall 평가:** pretrained Detector는 미사용 400장(801~1200)에서 Count MAE **4.56명/사진**, Head 위치 Precision **51.0%**, Recall **47.3%**(20px 기준)였다. `confidence=0.1`로 실행했고 낮은 점수의 Box는 Tracking 품질을 `uncertain`으로 남긴다. 공식 정답은 **추론 후 평가에만** 사용했다. 비교용 [Pixel Baseline](../src/crowd_risk/pixel_baseline.py)은 같은 400장에서 Count MAE **2.85명/사진**, Head Precision **36.9%**, Recall **38.5%**였다. 두 모델 모두 위치·Tracking 개선이 필요하다. RTMDet [연결 코드](../src/crowd_risk/rtmdet_adapter.py)는 있으나 이 PC에서 실행하지 않았다.

**피처 계산:** 10초 Window, 5초마다 갱신. 아래 9개만 사용한다. Tracking이 불확실한 Window에는 `feature_quality=partial`을 함께 낸다.

| 번호 | 피처 | 계산 |
|---:|---|---|
| 7 | 총 인구 수 | 골목 전체 `N_total`, 구역별 `N_z` |
| 8 | 단위 면적당 인구 밀도 | `N_z / 구역 면적` |
| 9 | 국부 최대 밀도 | 구역 내 1㎡ Cell의 최대 인원 |
| 10 | 인구 밀도 변화율 | 10초 전후 밀도 차이 ÷ 10초 |
| 13 | 평균 보행 속도 | 구역 내 Track별 속도 평균 |
| 18 | 고밀도 지속 시간 | 예시 `ρ_high` 이상이 연속된 시간 |
| 15 | 이동 방향 분포 | 상행·하행·가로 이동 비율 |
| 19 | 군중 간 거리 | 개인별 최근접 거리의 하위 10% 값 |
| 14 | 보행 속도 편차 | Track별 속도의 표준편차 |

Mall의 Head 정답으로 위치를 임시 연결하는 경로는 **계산 확인용**이다. 사진 픽셀에서 사람을 찾는 모델 성능으로 해석하지 않는다. CSRNet은 Count·밀도 비교에는 쓸 수 있지만 개인 속도·방향·거리를 만들지 못한다.

## 3. 피처 결합 → Label 없는 상대 등급

**방법:** 첫 구간에서 **A/B/C별로** 피처의 `p20·p80·p95`를 구해 **Label 없는 기준 분포**를 만든다. 각 구역에 기준 Window 39개가 있다. 이후 밀도 하나로 등급을 정하지 않고 아래 조건의 결합을 본다. [HSE](https://www.hse.gov.uk/Event-Safety/crowd-management-monitoring.htm)는 전체 인원, 국부 밀집, 이동 흐름, 병목 등을 함께 관찰하도록 안내한다. 이 자료는 **피처 선택 근거**이며 `p80·p95`가 안전 기준이라는 뜻은 아니다.

| research_grade | 프로토타입 규칙의 요지 |
|---:|---|
| 0 | 기준 분포에 비해 뚜렷한 밀집·축적 신호가 없음 |
| 1 | 밀집 또는 국부 밀집과 인원 증가가 관찰됨 |
| 2 | 밀집에 **속도 저하·짧은 거리·증가·지속·역방향 이동·속도 편차** 중 2개 이상이 겹치고 병목이 있음. 병목이 없으면 교란 신호 3개 이상이 필요. 또는 심한 국부 밀집이 병목에 있음 |
| 3 | 심한 국부 밀집이 **병목에서 지속**되고, 속도·거리·증가·역방향 이동 중 여러 신호가 함께 나타남 |

- **출력:** 구역·시각, 9개 피처, 성립한 **동적 신호**, **고정 지형 조건**, 단계별 규칙 충족 여부, `research_grade`, Tracking 품질. 결측 피처가 있으면 등급은 `null`. 모든 구역에 동일한 경사는 등급 상향에 사용하지 않는다. 역방향 비율은 구역 기준 `p95` 초과일 때만 켜며, B/C처럼 `p95=50%` 상한이면 구분력이 없어 제외한다.
- **해석:** 이는 **비지도 기준 분포 + 설명 가능한 규칙**으로 만든 상대 혼잡 신호다. 정상 분포에서 드문 상황이 실제 사고 위험이라는 증거는 아니다. 현재 pretrained Detector의 [결과 요약](../reports/torchvision_summary.json)은 0:152, 1:33, 2:20, 3:2, 미산출:27 Window다. **모든 Window의 Tracking 품질은 `partial`**이므로 결과는 시연용이다. 구역 경계를 넘는 Track 한 쌍은 구역 내부 속도 계산에서 제외한다.
- 실제 현장 위험등급으로 사용하려면 영상·사고/근접사고·현장 개입 기록과 담당자 판정으로 검증해야 한다. 그때 Label이 쌓이면 기존 XGBoost Ordinal Classifier를 비교 모델로 학습할 수 있다.

## 실행·교체 순서

**결과 확인 UI:** [오프라인 대시보드](../dashboard/mall_replay.html)는 A/B/C 상태 카드와 클릭 가능한 등급 타임라인을 먼저 보여준다. 선택한 시점에서 사진의 **가상** 구역 경계·Person Box, 지도 1㎡ 밀도·방향, 단계별 등급 규칙, 9개 피처의 **해당 구역 p20/p80/p95**, 결측·검출 성능·이상 징후를 연결한다. 저장된 결과를 재생하며 새 추론은 하지 않는다. [수정 전후 진단](dashboard_audit.md)과 [README](../README.md)에 근거와 생성 방법이 있다.

1. 현재: [프로젝트 README](../README.md)의 pretrained TorchVision Detector → 가상 매핑 → 9개 피처 → 구역별 `proxy-fit`/`proxy-score` 실행. 400장 기준 피처 Window 234개 중 27개는 등급 미산출.
2. Detector 개선: Mall/홍콩 사진의 누락·오검출 Box를 표시해 fine-tuning. 필요하면 RTMDet-tiny도 같은 Count·Head 기준으로 비교.
3. 홍콩 현장: 가상 원근·경사·시간 가정을 실측/Calibration으로 교체하고 STEP 1을 다시 검증.
4. 위험 검증: `research_grade`와 현장 판정을 비교해 오경보·놓친 사례를 확인한 뒤 등급 기준을 조정.
