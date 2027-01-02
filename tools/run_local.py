"""내 PC에서 전체 실험을 한 번에 돌린다: 사진 → 검출 → 피처 → v2/v3 등급 → 비교 → 대시보드.

사용 예
  python tools/run_local.py --mall "C:/.../lab/data/mall_dataset"
"""
from __future__ import annotations  # 타입 표기용 설정

import argparse  # 명령줄 옵션 도구
import hashlib  # 받은 파일이 정품인지 확인하는 도구
import os  # 운영체제 구분 도구
import subprocess  # 다른 명령을 실행하는 도구
import sys  # 지금 쓰는 파이썬 위치를 아는 도구
import urllib.request  # 파일 내려받기 도구
from pathlib import Path  # 파일 경로 도구

ROOT = Path(__file__).resolve().parents[1]  # 저장소 루트
LINK = ROOT.parent / "원본데이터" / "Mall_Dataset" / "mall_dataset"  # 코드가 기대하는 데이터 위치
NAME = "fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth"  # 검출 모델 가중치 파일명
WEIGHTS = ROOT / "models" / NAME  # 가중치 저장 위치
SHA = "907ea3f91ff92242bc1baea8049276a3e76bca48ce7560bd268cc029f37977b5"  # README에 적힌 정품 확인값
OUT = Path("outputs/mall_torchvision_conf01")  # 결과 폴더(대시보드가 읽는 위치)


def link_dataset(mall: Path) -> None:
    """사진 2,000장을 복사하지 않고 바로가기 폴더로 연결한다."""
    if (LINK / "mall_gt.mat").is_file():  # 이미 연결돼 있으면
        return  # 할 일 없음
    if not (mall / "mall_gt.mat").is_file():  # 데이터 폴더가 맞는지 확인
        raise SystemExit(f"mall_gt.mat이 없어요. Mall 폴더 경로를 확인해 주세요: {mall}")  # 안내 후 종료
    LINK.parent.mkdir(parents=True, exist_ok=True)  # 윗폴더 만들기
    if os.name == "nt":  # 윈도우면
        subprocess.run(["cmd", "/c", "mklink", "/J", str(LINK), str(mall.resolve())], check=True)  # 폴더 연결
    else:  # 맥·리눅스면
        LINK.symlink_to(mall.resolve(), target_is_directory=True)  # 심볼릭 링크


def get_weights() -> None:
    """가중치를 공식 주소에서 받고, 확인값이 다르면 쓰지 않는다."""
    if not WEIGHTS.is_file():  # 아직 없으면
        WEIGHTS.parent.mkdir(exist_ok=True)  # models 폴더 만들기
        print("가중치를 내려받는 중")  # 진행 표시
        part = WEIGHTS.with_suffix(".part")  # 받는 도중의 임시 이름
        urllib.request.urlretrieve("https://download.pytorch.org/models/" + NAME, part)  # 공식 주소에서 받기
        part.replace(WEIGHTS)  # 다 받은 뒤 정식 이름으로 변경
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:  # 확인값 비교
        raise SystemExit(f"가중치 파일이 손상됐어요. 지우고 다시 실행해 주세요: {WEIGHTS}")  # 다르면 종료


def run(*command: str) -> None:
    """저장소 루트에서 명령 하나를 실행하고, 실패하면 멈춘다."""
    print("\n>", " ".join(command))  # 무엇을 실행하는지 표시
    subprocess.run([sys.executable, "-X", "utf8", *command], cwd=ROOT, check=True)  # 한글이 깨지지 않게 실행


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # 옵션 설명
    parser.add_argument("--mall", type=Path, default=LINK, help="mall_gt.mat이 들어 있는 폴더")  # 데이터 위치
    parser.add_argument("--redo-detection", action="store_true", help="검출 결과가 있어도 다시 계산")  # 재계산 여부
    args = parser.parse_args()  # 옵션 읽기
    link_dataset(args.mall)  # 1) 데이터 연결
    tracks, features, reference = (str(OUT / n) for n in
                                   ("torchvision_tracks.csv", "torchvision_features.jsonl", "risk_reference.json"))  # 결과 파일
    if args.redo_detection or not (ROOT / features).is_file():  # 검출 결과가 없을 때만
        get_weights()  # 2) 가중치 준비
        run("run.py", "torchvision-run", "--start", "801", "--end", "1200", "--confidence", "0.1", "--out", str(OUT))  # 3) 사람 검출
    run("run.py", "pixel-evaluate", "--tracks", tracks, "--start", "801", "--end", "1200", "--out", str(OUT / "evaluation.json"))  # 4) 인원 오차
    run("run.py", "proxy-fit", "--features", features, "--out", reference)  # 5) 평소 범위 적합
    run("run.py", "proxy-score", "--features", features, "--reference", reference, "--rules", "v2",
        "--out", str(OUT / "research_grades_v2.jsonl"))  # 6) 기존 등급
    run("run.py", "proxy-score", "--features", features, "--reference", reference, "--rules", "v3",
        "--out", str(OUT / "research_grades.jsonl"))  # 7) 새 등급(대시보드가 읽음)
    run("tools/compare_grades.py", "--tracks", tracks, "--min-confidence", "0.1",
        "--out", "outputs/grade_comparison_torchvision")  # 8) v2·v3 비교
    run("run.py", "dashboard-export")  # 9) 대시보드 만들기
    print("\n완료. dashboard/mall_replay.html을 Chrome으로 열어 보세요.")  # 마무리 안내


if __name__ == "__main__":  # 직접 실행했을 때만
    main()  # 시작
