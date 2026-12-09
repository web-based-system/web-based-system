"""명세서 8~10장 프로토콜 단위 검사 (합성 데이터, 실제 데이터·DB 필요 없음).

  Episode 노출 횟수 · Reference 의 Episode 미사용 · Early/Late 같은 B_core · 같은 초기 모델 ·
  Rollback 결과와 Reference 일치 · Memory Bank 삭제 · k-NN 자기 자신 제외 · 결합 예측 · Gap · MIA 쌍
"""
import numpy as np
import pytest
import torch

import cnn
import history
import memory_bank


def ids(prefix, n):
    return [f"{prefix}_{i:05d}" for i in range(n)]


SPEC = {**history.DEFAULT_CONFIG}
BASE, EP = ids("base", 9500), ids("ep", 500)


@pytest.fixture(scope="module")
def batches():
    return history.make_batches(BASE, EP, 21, SPEC)


def test_batch_sizes_follow_spec(batches):
    assert batches["B_core"].shape == (160, 50)
    assert batches["B_fill"].shape == (40, 50)
    assert batches["E"].shape == (40, 50)
    assert batches["retain"].shape == (50, 50)
    for c in history.SCHEDULES:
        assert len(history.plan(c, batches)) == 200  # 총 200 Step 유지


def test_episode_used_exactly_four_times(batches):
    ep = set(EP)
    for c in ("early", "late"):
        counts = {}
        for _, b in history.plan(c, batches):
            for s in b:
                if s in ep:
                    counts[s] = counts.get(s, 0) + 1
        assert set(counts) == ep and set(counts.values()) == {4}


def test_reference_never_uses_episode(batches):
    ep = set(EP)
    for c in ("r_early", "r_late"):
        assert not any(s in ep for _, b in history.plan(c, batches) for s in b)
    assert not ep & set(batches["retain"].ravel())  # Fine-tuning 도 Base 만


def test_early_late_share_b_core_and_e(batches):
    def of(c, name):
        return sorted(str(s) for n, b in history.plan(c, batches) if n == name for s in b)

    assert of("early", "B_core") == of("late", "B_core")
    assert of("early", "E") == of("late", "E")
    assert history.SCHEDULES["early"] == ("E", "B_core") and history.SCHEDULES["late"] == ("B_core", "E")


def test_same_seed_same_batches(batches):
    again = history.make_batches(BASE, EP, 21, SPEC)
    for k in batches:
        assert np.array_equal(batches[k], again[k])


# ------------------------------------------------------------------ Rollback = Reference (작은 모델로)
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """작은 일정(B_core 4, B_fill 4, E 4 배치, 배치 5장)으로 4개 조건을 실제 학습합니다."""
    out = tmp_path_factory.mktemp("tiny")
    rng = np.random.default_rng(0)
    base_ids, ep_ids = ids("b", 40), ids("e", 5)
    all_ids = base_ids + ep_ids
    images = rng.integers(0, 256, (len(all_ids), 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, 10, len(all_ids))
    store = history.ImageStore(all_ids, images, labels)
    cfg = {**SPEC, "batch_size": 5, "core_batches": 4, "fill_batches": 4, "ft_steps": 2}
    b = history.make_batches(base_ids, ep_ids, 7, cfg)
    torch.manual_seed(0)
    base_path = out / "base.pt"
    torch.save(cnn.SpecCNN().state_dict(), base_path)
    steps = (0, 4, 8)
    orig = history.CHECKPOINT_STEPS
    history.CHECKPOINT_STEPS = steps
    try:
        finals, hashes = {}, {}
        for c in history.SCHEDULES:
            def on_ck(step, m, c=c):
                if step == 0:
                    hashes[c] = history.state_hash(m)
            model, _, _ = history.run_condition(c, base_path, b, store, cfg, 7, out, on_ck)
            finals[c] = cnn.predict(model, images)[0]
    finally:
        history.CHECKPOINT_STEPS = orig
    return {"out": out, "base": base_path, "b": b, "store": store, "cfg": cfg, "images": images,
            "finals": finals, "hashes": hashes}


def test_all_conditions_start_from_same_base(tiny):
    base_hash = history.state_hash(history.load_model(tiny["base"]))
    assert set(tiny["hashes"].values()) == {base_hash}


def test_checkpoint_has_optimizer_and_rng(tiny):
    ck = torch.load(tiny["out"] / "late_step004.pt", weights_only=False)
    assert {"model", "optimizer", "torch_rng", "numpy_rng", "step", "batch_sets"} <= set(ck)


@pytest.mark.parametrize("hist", ["early", "late"])
def test_rollback_matches_reference(tiny, hist):
    model, cost = history.rollback_replay(hist, tiny["out"], tiny["base"], tiny["b"], tiny["store"], tiny["cfg"], 7)
    probs = cnn.predict(model, tiny["images"])[0]
    ref = tiny["finals"][history.REFERENCE_OF[hist]]
    assert np.abs(probs - ref).max() <= history.DEFAULT_CONFIG["rollback_tolerance"]
    assert cost["restored_step"] == (0 if hist == "early" else 4)


# ------------------------------------------------------------------ Memory Bank · 예측 · 지표
def test_memory_bank_deletion(tmp_path):
    rng = np.random.default_rng(1)
    n_base, n_ep = 1000, 500
    path, after = tmp_path / "bank.npz", tmp_path / "bank_after.npz"
    memory_bank.save(path, ids("b", n_base) + ids("e", n_ep), np.r_[np.repeat(np.arange(10), 100), np.zeros(n_ep, int)],
                     ["base"] * n_base + ["episode"] * n_ep, rng.normal(size=(n_base + n_ep, 128)))
    summary, checks = memory_bank.delete_episode(path, after)
    assert summary["episode_count"] == 0 and summary["base_count"] == 1000 and summary["total"] == 1000
    assert all(checks.values())


def test_knn_excludes_self_and_uses_k5():
    feats = np.eye(8, 128)
    bank = {"ids": np.array(ids("x", 8)), "labels": np.arange(8) % 10, "roles": np.array(["base"] * 8),
            "features": feats}
    probs, neigh = memory_bank.knn(bank, feats[0], query_id="x_00000")
    assert len(neigh) == memory_bank.K == 5
    assert "x_00000" not in [n["image_id"] for n in neigh]
    assert probs.sum() == pytest.approx(1.0)


def test_combine_and_gap_formulas():
    p = np.array([[0.7, 0.3] + [0] * 8])
    q = np.array([[0.2, 0.8] + [0] * 8])
    assert np.allclose(memory_bank.combine(p, q), 0.8 * p + 0.2 * q)
    assert history.prediction_gap(p, q)[0] == pytest.approx(0.5)  # 0.5 × (0.5 + 0.5)


def test_mia_pairs_follow_spec():
    s1_forget, test = np.repeat(np.arange(10), 50), np.repeat(np.arange(10), 200)
    m, n = history.mia_pairs(s1_forget, test, 21)
    assert len(m) == len(n) == 500
    s2_forget = np.full(500, 3)
    m, n = history.mia_pairs(s2_forget, test, 21, cap_per_class=200)
    assert len(m) == len(n) == 200 and set(test[n]) == {3}
