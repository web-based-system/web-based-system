"""Memory Bank: 이미지 "특징 저장소" (명세서 6.2, 6.3, 9장 M1).

무엇인가?
  학습된 CNN(Base Checkpoint)으로 이미지 1,500장의 128차원 특징 벡터를 뽑아 저장해 둔 것입니다.
    - Base 이미지 1,000장 (클래스당 100장) + Episode(삭제 대상) 500장
    - 각 항목: 이미지 ID, 클래스, 특징 벡터, base/episode 구분
  새 이미지가 오면 특징이 가장 비슷한 5개(k-NN, Cosine Distance)를 찾아 그 클래스로 예측합니다.

결합 예측:  P_final = 0.8 × P_CNN + 0.2 × P_kNN

M1 Memory Deletion:
  Memory Bank 에서 Episode 500개만 지웁니다. CNN 은 건드리지 않습니다.
  → "저장된 데이터만 지운 효과"를 CNN 수정(M2, M3)과 따로 볼 수 있습니다.

Flask 와 DB 를 import 하지 않습니다.
파일: artifacts/models/<model_id>/bank.npz          (삭제 전, 1,500개)
      artifacts/models/<model_id>/bank_after_m1.npz (M1 뒤, 1,000개)
"""
import numpy as np

import cnn

K = 5             # 이웃 수
CNN_WEIGHT = 0.8  # 결합 예측에서 CNN 비율
BASE_PER_CLASS = 100


def build(model, base_images, base_labels, base_ids, ep_images, ep_labels, ep_ids, seed, path):
    """Base 에서 클래스당 100장을 seed 로 고르고, Episode 500장을 더해 1,500개 항목을 저장합니다."""
    rng = np.random.default_rng(seed)
    picked = []
    for c in range(10):
        idx = np.flatnonzero(base_labels == c)
        picked.extend(rng.choice(idx, size=BASE_PER_CLASS, replace=False).tolist())
    picked = sorted(picked)

    images = np.concatenate([base_images[picked], ep_images])
    labels = np.concatenate([base_labels[picked], ep_labels])
    ids = [base_ids[i] for i in picked] + list(ep_ids)
    roles = ["base"] * len(picked) + ["episode"] * len(ep_ids)

    _, feats = cnn.predict(model, images)  # Base Checkpoint 로 특징 추출 (이후로 바뀌지 않음)
    save(path, ids, labels, roles, feats)
    return summary(load(path))


def save(path, ids, labels, roles, feats):
    np.savez(path, ids=np.array(ids), labels=np.asarray(labels, dtype=np.int64),
             roles=np.array(roles), features=np.asarray(feats, dtype=np.float32))


def load(path):
    with np.load(path) as d:
        return {"ids": d["ids"].astype(str), "labels": d["labels"],
                "roles": d["roles"].astype(str), "features": d["features"]}


def summary(bank):
    """항목 수와 클래스별 개수 (GET /api/models/<id> 에 보여줄 내용)."""
    roles, labels = bank["roles"], bank["labels"]
    return {
        "total": int(len(roles)),
        "base_count": int((roles == "base").sum()),
        "episode_count": int((roles == "episode").sum()),
        "feature_dim": int(bank["features"].shape[1]),
        "base_class_counts": np.bincount(labels[roles == "base"], minlength=10).tolist(),
        "episode_class_counts": np.bincount(labels[roles == "episode"], minlength=10).tolist(),
    }


def delete_episode(path, after_path):
    """M1: Episode 항목만 지운 새 Memory Bank 를 저장합니다. 남은 Base 특징 값은 그대로입니다."""
    bank = load(path)
    keep = bank["roles"] == "base"
    save(after_path, bank["ids"][keep], bank["labels"][keep], bank["roles"][keep], bank["features"][keep])
    after = load(after_path)
    return summary(after), {
        "episode_items_after_is_0": int((after["roles"] == "episode").sum()) == 0,
        "base_items_after_is_1000": int((after["roles"] == "base").sum()) == 10 * BASE_PER_CLASS,
        "base_features_unchanged": bool(np.array_equal(after["features"], bank["features"][keep])),
    }


def knn(bank, feat, query_id=None):
    """Cosine Distance 로 가장 가까운 5개를 찾고, 그 클래스 비율을 확률로 돌려줍니다.

    질의 이미지가 Memory Bank 안에 있으면 자기 자신은 후보에서 뺍니다 (명세서 6.2).
    """
    a = bank["features"] / np.maximum(np.linalg.norm(bank["features"], axis=1, keepdims=True), 1e-12)
    q = feat / max(float(np.linalg.norm(feat)), 1e-12)
    dist = 1.0 - a @ q                       # cosine distance = 1 - cosine 유사도
    if query_id is not None:
        dist[bank["ids"] == query_id] = np.inf  # 자기 자신 제외
    order = np.argsort(dist, kind="stable")[:K]
    probs = np.bincount(bank["labels"][order], minlength=10) / K
    neighbors = [{"image_id": str(bank["ids"][i]), "label": int(bank["labels"][i]),
                  "role": str(bank["roles"][i]), "distance": round(float(dist[i]), 4)} for i in order]
    return probs, neighbors


def combine(cnn_probs, knn_probs):
    """P_final = 0.8 × P_CNN + 0.2 × P_kNN"""
    return CNN_WEIGHT * cnn_probs + (1 - CNN_WEIGHT) * knn_probs


def predict_many(cnn_probs, feats, ids, bank):
    """여러 이미지의 CNN / Memory Bank(kNN) / 결합 확률을 한꺼번에 계산합니다."""
    knn_probs = np.stack([knn(bank, feats[i], ids[i])[0] for i in range(len(ids))])
    return {"cnn": cnn_probs, "knn": knn_probs, "combined": combine(cnn_probs, knn_probs)}


def accuracy(probs, labels):
    return round(float((probs.argmax(1) == labels).mean()), 4)
