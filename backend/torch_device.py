"""학습·예측에 쓸 장치(CPU/GPU) 고르기.

Flask 와 DB 를 import 하지 않습니다. cnn.DEVICE 가 이 모듈의 DEVICE 를 그대로 쓰므로
history.py, improve.py, memory_bank.py 도 모두 같은 장치에서 돌아갑니다.

고르는 순서 (환경변수 TORCH_DEVICE 가 없을 때):
  1) cuda : NVIDIA GPU + CUDA 용 PyTorch 가 설치되어 있으면
  2) mps  : Apple Silicon Mac (M1/M2/...) 의 GPU
  3) cpu  : 그 밖의 경우

강제로 정하고 싶으면 서버를 켜기 전에 환경변수를 줍니다.
  TORCH_DEVICE=cpu   python backend/app.py    (GPU 가 있어도 CPU 로)
  TORCH_DEVICE=cuda:1 python backend/app.py   (GPU 가 여러 개일 때 두 번째 GPU)

모델 가중치·옵티마이저만 이 장치에 올라가고, 예측 결과(numpy)와 저장 파일(.pt/.npz)은
지금처럼 CPU 쪽으로 옮겨서 다룹니다 (cnn.predict 의 .cpu().numpy()).
"""
import os

import torch


def _mps_available():
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def pick_device():
    """환경변수 TORCH_DEVICE → cuda → mps → cpu 순서로 장치 이름(str)을 돌려줍니다."""
    wanted = os.environ.get("TORCH_DEVICE", "").strip().lower()
    if wanted and wanted != "auto":
        if wanted.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("TORCH_DEVICE=%s 인데 CUDA 를 쓸 수 없습니다 (torch.cuda.is_available() = False)" % wanted)
        if wanted == "mps" and not _mps_available():
            raise RuntimeError("TORCH_DEVICE=mps 인데 MPS 를 쓸 수 없습니다")
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def describe(device):
    """서버 로그에 찍을 한 줄 설명. 예) 'cuda (NVIDIA GeForce RTX 3060)'."""
    if device.startswith("cuda"):
        index = torch.device(device).index or 0
        return "%s (%s)" % (device, torch.cuda.get_device_name(index))
    if device == "mps":
        return "mps (Apple GPU)"
    return "cpu"


DEVICE = pick_device()

# 같은 seed → 같은 결과가 GPU 에서도 나오도록 cuDNN 의 자동 알고리즘 선택을 끕니다.
# (CPU 와 GPU 사이의 결과는 소수점 끝자리가 조금 다를 수 있습니다.)
if DEVICE.startswith("cuda"):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

print("[torch_device] 학습·예측 장치:", describe(DEVICE), flush=True)
