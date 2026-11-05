"""결정적 가짜 값 생성기.

같은 키를 넣으면 항상 같은 값이 나오므로 화면을 새로고침해도 숫자가 바뀌지 않습니다.
실제 모델 코드가 연결되면 이 모듈은 쓰이지 않게 됩니다.
"""
import hashlib

import numpy as np


def rng_for(*keys):
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def probs(rng, label, confidence, num_classes=10):
    """정답 클래스 확률이 대략 confidence 근처인 확률 벡터."""
    conf = float(np.clip(confidence + rng.normal(0, 0.15), 0.02, 0.98))
    # 가끔은 다른 클래스로 틀리게
    top = label if rng.random() < conf + 0.1 else int(rng.integers(num_classes))
    rest = rng.dirichlet(np.ones(num_classes - 1)) * (1 - conf)
    p = np.insert(rest, top, conf)
    return p / p.sum()


def r(x, nd=4):
    return round(float(x), nd)
