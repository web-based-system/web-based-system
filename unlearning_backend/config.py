"""서버 설정. 환경변수로 덮어쓸 수 있습니다."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # SQLite DB 파일 위치
    DATABASE = os.environ.get("UNLEARN_DB", os.path.join(BASE_DIR, "instance", "unlearning.db"))
    # 데이터/분할/예측 파일이 저장되는 루트 (명세서 3.2의 data/ 구조)
    DATA_DIR = os.environ.get("UNLEARN_DATA_DIR", os.path.join(BASE_DIR, "data"))
    # 체크포인트, 실험 결과 저장 위치
    RUNS_DIR = os.environ.get("UNLEARN_RUNS_DIR", os.path.join(BASE_DIR, "runs"))
    # 데이터셋 소스: "auto" | "torchvision" | "synthetic"
    #   auto: torchvision이 설치되어 있으면 실제 데이터, 없으면 synthetic(가짜 라벨)
    DATASET_SOURCE = os.environ.get("UNLEARN_DATASET_SOURCE", "auto")
    # torchvision이 원본 데이터를 자동 다운로드할지 여부
    DATASET_DOWNLOAD = os.environ.get("UNLEARN_DATASET_DOWNLOAD", "1") == "1"
    # 백그라운드 작업 동시 실행 수 (GPU 1개면 1 권장)
    JOB_WORKERS = int(os.environ.get("UNLEARN_JOB_WORKERS", "1"))
    # mock 작업이 진행 상황을 흉내 내며 기다리는 시간(초). 테스트에서는 0
    MOCK_STEP_DELAY = float(os.environ.get("UNLEARN_MOCK_DELAY", "0.05"))
    JSON_AS_ASCII = False
    JSON_SORT_KEYS = False
