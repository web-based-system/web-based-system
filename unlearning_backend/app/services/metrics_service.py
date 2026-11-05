"""정량 평가 (명세서 10장) — 실제 구현.

예측 확률만 있으면 계산되므로, model_service가 실제 모델로 바뀌어도 이 파일은 그대로 쓸 수 있습니다.
"""
import numpy as np

EPS = 1e-12


def accuracy(probs, labels):
    return float((np.argmax(probs, 1) == labels).mean()) if len(labels) else None


def ce_loss_each(probs, labels):
    return -np.log(np.clip(probs[np.arange(len(labels)), labels], EPS, 1))


def class_accuracy(probs, labels, num_classes=10):
    pred = np.argmax(probs, 1)
    return [float((pred[labels == c] == c).mean()) if (labels == c).any() else None for c in range(num_classes)]


def prediction_gap(p_model, p_ref):
    """Gap(x) = 0.5 × Σ_c |P_model(c|x) − P_reference(c|x)|  (샘플별 배열 반환)"""
    return 0.5 * np.abs(np.asarray(p_model) - np.asarray(p_ref)).sum(1)


def roc_auc(scores, is_member):
    """Mann-Whitney 방식 ROC-AUC (sklearn 없이)."""
    scores, is_member = np.asarray(scores, float), np.asarray(is_member, bool)
    pos, neg = scores[is_member], scores[~is_member]
    if len(pos) == 0 or len(neg) == 0:
        return None
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # 동점 평균 순위
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc_curve(scores, is_member, points=50):
    scores, is_member = np.asarray(scores, float), np.asarray(is_member, bool)
    ths = np.quantile(scores, np.linspace(1, 0, points))
    P, N = is_member.sum(), (~is_member).sum()
    return [{"fpr": round(float(((scores >= t) & ~is_member).sum() / N), 4),
             "tpr": round(float(((scores >= t) & is_member).sum() / P), 4)} for t in ths]


def mia(member_probs, member_labels, nonmember_probs, nonmember_labels):
    """Loss 기반 MIA (명세서 10.3): loss가 낮을수록 member로 판단 → score = -loss"""
    s_m = -ce_loss_each(member_probs, member_labels)
    s_n = -ce_loss_each(nonmember_probs, nonmember_labels)
    scores = np.concatenate([s_m, s_n])
    member = np.concatenate([np.ones(len(s_m), bool), np.zeros(len(s_n), bool)])
    return {"auc": roc_auc(scores, member), "roc": roc_curve(scores, member),
            "n_member": int(len(s_m)), "n_nonmember": int(len(s_n))}


def mia_pairs(scenario, target_class, forget_labels, test_labels, seed=0):
    """MIA에 쓸 member/non-member 인덱스.
    S1: Episode 500 ↔ 같은 클래스 분포의 Public Test 500
    S2: 클래스 3 Episode 200 ↔ 클래스 3 Public Test 200
    """
    rng = np.random.default_rng(seed)
    forget_labels, test_labels = np.asarray(forget_labels), np.asarray(test_labels)
    if scenario == "S2":
        m = rng.choice(np.flatnonzero(forget_labels == target_class), 200, replace=False)
        n = rng.choice(np.flatnonzero(test_labels == target_class), 200, replace=False)
        return np.sort(m), np.sort(n)
    m = np.arange(len(forget_labels))
    n = []
    for c in np.unique(forget_labels):
        k = int((forget_labels == c).sum())
        n.extend(rng.choice(np.flatnonzero(test_labels == c), k, replace=False).tolist())
    return m, np.sort(np.array(n))


def evaluate(preds, ref, scenario, target_class, seed):
    """preds/ref: {"forget"|"retain"|"test": {"labels": (N,), "final": (N,10)}}
    반환: metrics.csv 한 줄에 해당하는 dict + ROC 곡선
    """
    out = {}
    for name, key in (("forget", "forget"), ("retain", "retain"), ("test", "test")):
        p, y = preds[key]["final"], preds[key]["labels"]
        out[f"{name}_acc"] = round(accuracy(p, y), 4)
        out[f"{name}_loss"] = round(float(ce_loss_each(p, y).mean()), 4)
        out[f"gap_{name}"] = round(float(prediction_gap(p, ref[key]["final"]).mean()), 4)
    out["class_acc"] = [None if a is None else round(a, 4) for a in class_accuracy(preds["test"]["final"], preds["test"]["labels"])]
    mi, ni = mia_pairs(scenario, target_class, preds["forget"]["labels"], preds["test"]["labels"], seed)
    m = mia(preds["forget"]["final"][mi], preds["forget"]["labels"][mi],
            preds["test"]["final"][ni], preds["test"]["labels"][ni])
    out["mia_auc"] = None if m["auc"] is None else round(m["auc"], 4)
    return out, m["roc"]
