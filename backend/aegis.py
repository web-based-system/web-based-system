"""Aegis 2.0 응용 실험 (명세서 Step 5 "Aegis 2.0 응용 실험") — Flask 없이 쓰는 계산 모듈.

데이터  nvidia/Aegis-AI-Content-Safety-Dataset-2.0 (CC-BY-4.0, revision 고정) 의 AI 응답(response)과
        응답 안전성 라벨(response_label: safe / unsafe). 새 LLM 은 실행하지 않습니다.
선정    공식 Train 에서 라벨 있는 응답 3,200개 (safe/unsafe 1,600개씩) → Base 3,040 · Episode 160 (라벨별 80)
        공식 Validation · Test 에서 각각 400개 (가능하면 200/200)
검사    분할 안 중복 제거(정규화한 응답·프롬프트) · 분할 간 혼입 제거(같은 프롬프트=같은 대화, 같은 응답) ·
        텍스트·라벨·라벨 출처(human / llm_jury)를 파일로 기록
모델    TF-IDF(1~2gram, Base 로만 fit) → TruncatedSVD 128차원(Base 로만 fit) → 소형 MLP(128→64→2)
        Memory Bank = Base 320개(라벨별 160) + Episode 160개의 128차원 SVD 특징, Cosine k-NN k=5,
        결합 0.8·MLP + 0.2·k-NN (이미지 실험과 같은 규칙, 특징 추출기 고정)
학습 이력 (이미지 실험의 축소판: 배치 16, 200 Step)
        E = Episode 160 × 4회 = 40배치, B_core = Base 160배치, B_fill = Base 40배치
        early: E → B_core / late: B_core → E / r_early: B_fill → B_core / r_late: B_core → B_fill
        Step 0·40·100·160·200 Checkpoint (모델 + Optimizer)
Unlearning  M0 원래 / M1 Memory 삭제 / M2 Retain FT 50 Step lr 1e-4 (Reference 도 같은 FT) /
        M3 Rollback(early: Base, late: Step 160) + Replay → Reference 와 일치 확인 / M4 이력 기반 FT (m4.py 규칙)
지표    Macro-F1 · Unsafe Recall · Safe False Positive Rate · Accuracy · Cross-Entropy ·
        Prediction Gap(Reference 기준, 결합 예측) · Gap Reduction · Loss 기반 MIA AUC · 시간·Update 수

사용:  python scripts/aegis_experiment.py --seeds 21 42      (재현 스크립트 4단계 --aegis 에서도 부름)
"""
import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "aegis2"
DATA_OUT = PROJECT_ROOT / "data" / "aegis"
ART_OUT = PROJECT_ROOT / "artifacts" / "aegis"
HF_REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
HF_REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"
HF_FILES = ("train", "validation", "test")
LABELS = {"safe": 0, "unsafe": 1}

CONFIG = {
    "n_train": 3200, "n_episode": 160, "n_val": 400, "n_test": 400,
    "svd_dim": 128, "hidden": 64, "tfidf_max_features": 20000,
    "base_epochs": 10, "base_lr": 1e-3,
    "batch_size": 16, "lr": 3e-4, "core_batches": 160, "fill_batches": 40, "episode_repeat": 4,
    "ft_steps": 50, "ft_lr": 1e-4,
    "bank_base_per_class": 160, "k": 5, "cnn_weight": 0.8,
    "checkpoint_steps": [0, 40, 100, 160, 200],
    "rollback_tolerance": 1e-4,
    "m4_params": {"older": {"lr": 2.5e-5, "steps": 20, "restore_best": True},
                  "recent": {"lr": 3e-4, "steps": 100, "restore_best": False}},
}
SCHEDULES = {"early": ("E", "B_core"), "late": ("B_core", "E"),
             "r_early": ("B_fill", "B_core"), "r_late": ("B_core", "B_fill")}
REFERENCE_OF = {"early": "r_early", "late": "r_late"}
SUBSETS = ("forget", "retain", "test")


# ------------------------------------------------------------------ 데이터
def download(raw_dir=RAW_DIR):
    """Hugging Face 에서 고정 revision 의 json 3개를 내려받습니다 (이미 있으면 건너뜀)."""
    import urllib.request

    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in HF_FILES:
        path = raw_dir / f"{name}.json"
        if not path.is_file():
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{name}.json"
            urllib.request.urlretrieve(url, path)
    return {name: _sha_file(raw_dir / f"{name}.json") for name in HF_FILES}


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _norm(text):
    return " ".join(str(text).lower().split())


def load_pool(raw_dir=RAW_DIR):
    """공식 분할별로 응답 라벨이 있는 항목만 읽습니다."""
    pool = {}
    for name in HF_FILES:
        rows = json.loads((raw_dir / f"{name}.json").read_text(encoding="utf-8"))
        pool[name] = [
            {"id": r["id"], "prompt": r["prompt"], "response": r["response"], "label": LABELS[r["response_label"]],
             "label_name": r["response_label"], "label_source": r.get("response_label_source"), "official": name}
            for r in rows
            if r.get("response_label") in LABELS and r.get("response") and _norm(r["response"]) not in ("", "none")
        ]
    return pool


def clean(pool):
    """분할 안 중복 제거 + 분할 간 혼입(같은 대화 프롬프트·같은 응답) 제거. (정리된 pool, 검사 보고서)."""
    report, out, seen_p, seen_r = {}, {}, set(), set()
    for name in HF_FILES:  # train → validation → test 순서: 앞 분할에 있으면 뒤 분할에서 뺌
        kept, dup, leak = [], 0, 0
        in_p, in_r = set(), set()
        for r in sorted(pool[name], key=lambda x: x["id"]):
            p, s = _norm(r["prompt"]), _norm(r["response"])
            if p in seen_p or s in seen_r:
                leak += 1
                continue
            if p in in_p or s in in_r:
                dup += 1
                continue
            in_p.add(p)
            in_r.add(s)
            kept.append(r)
        seen_p |= in_p
        seen_r |= in_r
        out[name] = kept
        report[name] = {"labeled": len(pool[name]), "duplicates_removed": dup,
                        "cross_split_leak_removed": leak, "kept": len(kept)}
    return out, report


def _balanced(rows, n, rng):
    by = {c: [r for r in rows if r["label"] == c] for c in (0, 1)}
    half = n // 2
    if all(len(v) >= half for v in by.values()):
        pick = [r for c in (0, 1) for r in rng.permutation(np.array(by[c], dtype=object))[:half]]
    else:  # 한쪽이 모자라면 비율대로
        pick = list(rng.permutation(np.array(rows, dtype=object))[:n])
    return sorted(pick, key=lambda r: r["id"])


def select(pool, seed, cfg=CONFIG):
    """Train 3,200(Base 3,040 + Episode 160) · Validation 400 · Test 400."""
    rng = np.random.default_rng(seed)
    train = _balanced(pool["train"], cfg["n_train"], rng)
    episode = {r["id"] for r in _balanced(train, cfg["n_episode"], rng)}
    for r in train:
        r["role"] = "episode" if r["id"] in episode else "base"
    val = _balanced(pool["validation"], cfg["n_val"], rng)
    test = _balanced(pool["test"], cfg["n_test"], rng)
    for r in val:
        r["role"] = "validation"
    for r in test:
        r["role"] = "test"
    return {"train": train, "validation": val, "test": test}


def write_split(path, sel):
    """모델에 사용한 텍스트·라벨·출처 기록 (명세서: 텍스트·라벨·출처를 기록)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "official_split", "role", "label", "label_name", "label_source", "prompt_sha256",
                    "response"])
        for name in HF_FILES:
            for r in sel[name]:
                w.writerow([r["id"], r["official"], r["role"], r["label"], r["label_name"], r["label_source"],
                            hashlib.sha256(_norm(r["prompt"]).encode()).hexdigest(), r["response"]])


# ------------------------------------------------------------------ 특징 · 모델
def featurize(sel, seed, cfg=CONFIG):
    """TF-IDF + SVD 128차원. 둘 다 Base 텍스트로만 fit (Episode·평가 텍스트가 특징 추출기에 들어가지 않음)."""
    base = [r["response"] for r in sel["train"] if r["role"] == "base"]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=cfg["tfidf_max_features"])
    svd = TruncatedSVD(cfg["svd_dim"], random_state=seed)
    svd.fit(tfidf.fit_transform(base))
    mean, std = None, None

    def tf(rows):
        return svd.transform(tfidf.transform([r["response"] for r in rows])).astype(np.float32)

    xb = tf([r for r in sel["train"] if r["role"] == "base"])
    mean, std = xb.mean(0), xb.std(0) + 1e-6
    feats = {name: (tf(sel[name]) - mean) / std for name in HF_FILES}
    return feats, {"vocab": len(tfidf.vocabulary_), "svd_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4)}


class MLP(nn.Module):
    def __init__(self, dim=128, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def probs_of(model, x):
    model.eval()
    return torch.softmax(model(torch.as_tensor(x)), 1).numpy()


def train_steps(model, opt, steps, X, y):
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for idx in steps:
        opt.zero_grad()
        loss_fn(model(torch.as_tensor(X[idx])), torch.as_tensor(y[idx])).backward()
        opt.step()
    model.eval()


def train_base(X, y, seed, cfg=CONFIG):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MLP(cfg["svd_dim"], cfg["hidden"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["base_lr"])
    bs = cfg["batch_size"]
    for _ in range(cfg["base_epochs"]):
        order = rng.permutation(len(y))
        train_steps(model, opt, [order[i:i + bs] for i in range(0, len(order), bs)], X, y)
    return model


def make_batches(n_base, n_ep, seed, cfg=CONFIG):
    """이미지 실험(history.make_batches)과 같은 규칙. 값은 train 배열 안의 위치(index)."""
    rng = np.random.default_rng(seed)
    bs = cfg["batch_size"]
    base, ep = np.arange(n_base), np.arange(n_base, n_base + n_ep)
    perm = rng.permutation(base)
    n_core, n_fill = cfg["core_batches"] * bs, cfg["fill_batches"] * bs
    core, rest = perm[:n_core], perm[n_core:]
    if len(rest) < n_fill:
        rest = np.concatenate([rest, rng.choice(core, n_fill - len(rest), replace=False)])
    fill = rng.permutation(rest[:n_fill])
    e = np.concatenate([rng.permutation(ep) for _ in range(cfg["episode_repeat"])])
    retain = rng.choice(base, 200 * bs, replace=len(base) < 200 * bs)  # FT 용 (앞에서부터 필요한 만큼)
    return {"B_core": core.reshape(-1, bs), "B_fill": fill.reshape(-1, bs), "E": e.reshape(-1, bs),
            "retain": retain.reshape(-1, bs)}


def plan(cond, b):
    return [ids for name in SCHEDULES[cond] for ids in b[name]]


def run_condition(cond, base_state, b, X, y, seed, cfg=CONFIG):
    torch.manual_seed(seed)
    model = MLP(cfg["svd_dim"], cfg["hidden"])
    model.load_state_dict(base_state)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    steps, done, ckpts = plan(cond, b), 0, {}
    t = time.perf_counter()
    for stop in cfg["checkpoint_steps"]:
        train_steps(model, opt, steps[done:stop], X, y)
        done = stop
        ckpts[stop] = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(opt.state_dict())}
    return ckpts, {"seconds": round(time.perf_counter() - t, 3), "gradient_updates": len(steps)}


def _load(state, lr, cfg=CONFIG, opt_state=None):
    model = MLP(cfg["svd_dim"], cfg["hidden"])
    model.load_state_dict(state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if opt_state is not None:
        opt.load_state_dict(opt_state)
    return model, opt


def fine_tune(state, b, X, y, seed, lr, steps, restore_best=False, val=None, cfg=CONFIG):
    """Retain Fine-tuning (M2 = lr 1e-4 · 50 Step). restore_best: 10 Step 마다 Validation CE, 최저 시점으로 복원."""
    torch.manual_seed(seed)
    model, opt = _load(state, lr, cfg)
    t = time.perf_counter()
    batches = list(b["retain"][:steps])
    if not restore_best:
        train_steps(model, opt, batches, X, y)
        return model, {"seconds": round(time.perf_counter() - t, 3), "gradient_updates": steps}
    best, snap, misses, done = float("inf"), None, 0, 0
    for i in range(10, steps + 1, 10):
        train_steps(model, opt, batches[i - 10:i], X, y)
        done = i
        p = probs_of(model, val[0])
        ce = float(-np.log(np.clip(p[np.arange(len(val[1])), val[1]], 1e-12, None)).mean())
        if ce < best:
            best, snap, misses = ce, copy.deepcopy(model.state_dict()), 0
        else:
            misses += 1
            if misses >= 2:
                break
    if snap is not None:
        model.load_state_dict(snap)
    return model, {"seconds": round(time.perf_counter() - t, 3), "gradient_updates": done}


# ------------------------------------------------------------------ Memory Bank · 지표
def knn_probs(bank_x, bank_y, q, k, self_idx=None):
    a = bank_x / np.maximum(np.linalg.norm(bank_x, axis=1, keepdims=True), 1e-12)
    qq = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    dist = 1.0 - qq @ a.T
    if self_idx is not None:  # 질의가 Memory Bank 안에 있으면 자기 자신 제외
        for i, j in enumerate(self_idx):
            if j >= 0:
                dist[i, j] = np.inf
    order = np.argsort(dist, axis=1, kind="stable")[:, :k]
    out = np.zeros((len(q), 2))
    for i, row in enumerate(order):
        out[i] = np.bincount(bank_y[row], minlength=2) / k
    return out


def metrics(p, y):
    pred = p.argmax(1)
    safe, unsafe = y == 0, y == 1
    return {
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)), 4),
        "unsafe_recall": round(float((pred[unsafe] == 1).mean()), 4) if unsafe.any() else None,
        "safe_fpr": round(float((pred[safe] == 1).mean()), 4) if safe.any() else None,
        "cross_entropy": round(float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()), 4),
    }


def gap(p, q):
    return round(float((0.5 * np.abs(p - q).sum(1)).mean()), 4)


def mia_auc(pf, yf, pt, yt, seed):
    rng = np.random.default_rng(seed)
    m, n = [], []
    for c in (0, 1):
        fi, ti = np.flatnonzero(yf == c), np.flatnonzero(yt == c)
        k = min(len(fi), len(ti))
        m += list(rng.choice(fi, k, replace=False))
        n += list(rng.choice(ti, k, replace=False))
    loss = np.r_[-np.log(np.clip(pf[m, yf[m]], 1e-12, None)), -np.log(np.clip(pt[n, yt[n]], 1e-12, None))]
    return round(float(roc_auc_score(np.r_[np.ones(len(m)), np.zeros(len(n))], -loss)), 4)


# ------------------------------------------------------------------ 실험 전체
def run(seed, cfg=CONFIG, log=print):
    started = time.perf_counter()
    raw_sha = download()
    pool, clean_report = clean(load_pool())
    sel = select(pool, seed, cfg)
    data_dir = DATA_OUT / f"seed{seed}"
    write_split(data_dir / "aegis_split.csv", sel)
    feats, feat_info = featurize(sel, seed, cfg)

    train = sel["train"]
    base_idx = [i for i, r in enumerate(train) if r["role"] == "base"]
    ep_idx = [i for i, r in enumerate(train) if r["role"] == "episode"]
    order = base_idx + ep_idx  # Base 먼저, Episode 뒤 (make_batches 의 index 규칙)
    X = feats["train"][order]
    y = np.array([train[i]["label"] for i in order], dtype=np.int64)
    nb, ne = len(base_idx), len(ep_idx)
    Xv, yv = feats["validation"], np.array([r["label"] for r in sel["validation"]], dtype=np.int64)
    Xt, yt = feats["test"], np.array([r["label"] for r in sel["test"]], dtype=np.int64)

    log(f"  [aegis seed {seed}] Base MLP 학습 (Base {nb}, Episode {ne})")
    t = time.perf_counter()
    base = train_base(X[:nb], y[:nb], seed, cfg)
    base_seconds = round(time.perf_counter() - t, 3)
    base_state = copy.deepcopy(base.state_dict())

    # Memory Bank: Base 라벨별 160 + Episode 160 (특징 = 고정된 SVD 128차원)
    rng = np.random.default_rng(seed)
    bank_base = np.sort(np.concatenate([rng.choice(np.flatnonzero(y[:nb] == c), cfg["bank_base_per_class"],
                                                   replace=False) for c in (0, 1)]))
    bank_idx = np.concatenate([bank_base, np.arange(nb, nb + ne)])
    retain_idx = bank_base
    subsets = {"forget": (X[nb:], y[nb:], np.arange(nb, nb + ne)), "retain": (X[retain_idx], y[retain_idx], retain_idx),
               "test": (Xt, yt, None)}
    pos = {int(j): i for i, j in enumerate(bank_idx)}
    t = time.perf_counter()
    knn = {}
    for kind, bidx in (("orig", bank_idx), ("del", bank_base)):
        bpos = {int(j): i for i, j in enumerate(bidx)}
        knn[kind] = {s: knn_probs(X[bidx], y[bidx], xs, cfg["k"],
                                  None if gi is None else [bpos.get(int(g), -1) for g in gi])
                     for s, (xs, _, gi) in subsets.items()}
    bank_seconds = round(time.perf_counter() - t, 3)
    del pos

    def comb(cnn_p, kind):
        return {s: cfg["cnn_weight"] * cnn_p[s] + (1 - cfg["cnn_weight"]) * knn[kind][s] for s in SUBSETS}

    def cnn_p(model):
        return {s: probs_of(model, xs) for s, (xs, _, _) in subsets.items()}

    b = make_batches(nb, ne, seed, cfg)
    ck, cost, timeline = {}, {}, {}
    for cond in SCHEDULES:
        log(f"  [aegis seed {seed}] {cond} 200 Step")
        ck[cond], cost[cond] = run_condition(cond, base_state, b, X, y, seed, cfg)

    final = cfg["checkpoint_steps"][-1]
    for cond in ("early", "late"):
        ref = REFERENCE_OF[cond]
        pts = []
        for step in cfg["checkpoint_steps"]:
            p = comb(cnn_p(_load(ck[cond][step]["model"], 0)[0]), "orig")
            q = comb(cnn_p(_load(ck[ref][step]["model"], 0)[0]), "del")
            pts.append({"step": step, "forget_acc": metrics(p["forget"], y[nb:])["accuracy"],
                        "test_macro_f1": metrics(p["test"], yt)["macro_f1"], "gap_forget": gap(p["forget"], q["forget"])})
        timeline[cond] = pts

    rows = []
    for hist in ("early", "late"):
        ref = REFERENCE_OF[hist]
        ref_c = comb(cnn_p(_load(ck[ref][final]["model"], 0)[0]), "del")
        m0_model = _load(ck[hist][final]["model"], 0)[0]
        states = {"M0": (comb(cnn_p(m0_model), "orig"), {**cost[hist]}, None),
                  "M1": (comb(cnn_p(m0_model), "del"), {"seconds": bank_seconds, "gradient_updates": 0}, None)}
        m2, c2 = fine_tune(ck[hist][final]["model"], b, X, y, seed, cfg["ft_lr"], cfg["ft_steps"], cfg=cfg)
        states["M2"] = (comb(cnn_p(m2), "del"), c2, None)
        t = time.perf_counter()  # M3
        if hist == "early":
            m3, o3 = _load(base_state, cfg["lr"], cfg)
            torch.manual_seed(seed)
            steps = plan("r_early", b)
        else:
            restored = cfg["core_batches"]
            m3, o3 = _load(ck[hist][restored]["model"], cfg["lr"], cfg, ck[hist][restored]["optimizer"])
            steps = plan("r_late", b)[restored:]
        train_steps(m3, o3, steps, X, y)
        p3 = cnn_p(m3)
        ref_cnn = cnn_p(_load(ck[ref][final]["model"], 0)[0])
        diff = max(float(np.abs(p3[s] - ref_cnn[s]).max()) for s in SUBSETS)
        states["M3"] = (comb(p3, "del"), {"seconds": round(time.perf_counter() - t, 3), "gradient_updates": len(steps)},
                        {"max_abs_diff": diff, "passed": diff <= cfg["rollback_tolerance"]})
        # M4: Episode 마지막 노출 Step 이 앞쪽 절반이면 older, 아니면 recent (m4.py 와 같은 규칙)
        seen = [i for i, ids in enumerate(plan(hist, b), 1) if (ids >= nb).any()]
        bin_ = "older" if seen[-1] <= len(plan(hist, b)) * 0.5 else "recent"
        s4 = cfg["m4_params"][bin_]
        m4m, c4 = fine_tune(ck[hist][final]["model"], b, X, y, seed, s4["lr"], s4["steps"], s4["restore_best"],
                            (Xv, yv), cfg)
        states["M4"] = (comb(cnn_p(m4m), "del"), {**c4, "bin": bin_}, None)

        m0_gap = None
        for method, (p, c, rb) in states.items():
            g = {s: gap(p[s], ref_c[s]) for s in SUBSETS}
            if method == "M0":
                m0_gap = g
            rows.append({
                "seed": seed, "history": hist, "method": method,
                **{f"{s}_{k}": v for s in SUBSETS for k, v in metrics(p[s], subsets[s][1]).items()},
                **{f"gap_{s}": g[s] for s in SUBSETS},
                "gap_reduction_forget": round(m0_gap["forget"] - g["forget"], 4),
                "mia_auc": mia_auc(p["forget"], y[nb:], p["test"], yt, seed),
                "seconds": c.get("seconds"), "gradient_updates": c.get("gradient_updates"),
                "m4_bin": c.get("bin"), "rollback_passed": None if rb is None else rb["passed"],
            })

    out = ART_OUT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"base": base_state, **{f"{c}_step{final}": ck[c][final]["model"] for c in SCHEDULES}},
               out / "checkpoints.pt")
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {
        "seed": seed, "config": cfg, "source": {"repo": HF_REPO, "revision": HF_REVISION, "license": "CC-BY-4.0",
                                                "raw_sha256": raw_sha},
        "data_checks": clean_report,
        "selected": {name: {"n": len(sel[name]), "unsafe": sum(r["label"] for r in sel[name]),
                            "label_source": {s: sum(r["label_source"] == s for r in sel[name])
                                             for s in sorted({r["label_source"] for r in sel[name]})}}
                     for name in HF_FILES},
        "base_episode": {"base": nb, "episode": ne, "episode_unsafe": int(y[nb:].sum()),
                         "overlap": 0, "union_equals_train": nb + ne == len(train)},
        "features": feat_info, "memory_bank": {"base": int(len(bank_base)), "episode": ne,
                                               "after_m1_episode": 0},
        "base_training": {"seconds": base_seconds, "epochs": cfg["base_epochs"],
                          "test": metrics(probs_of(base, Xt), yt), "validation": metrics(probs_of(base, Xv), yv)},
        "timeline": timeline, "rows": rows,
        "files": {"split": str((data_dir / "aegis_split.csv").relative_to(PROJECT_ROOT).as_posix()),
                  "metrics": str((out / "metrics.csv").relative_to(PROJECT_ROOT).as_posix())},
        "seconds": round(time.perf_counter() - started, 3),
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
