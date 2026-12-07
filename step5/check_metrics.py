"""Independently recompute the saved STEP5 metrics using aligned Parquet arrays."""
import csv
import math

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

from method import require
from evaluation.step2_metrics import LOSS_EPSILON
from ml.step3_prediction import COUNTS

KINDS = ("model", "knn", "combined")


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def probabilities(path):
    table = pq.read_table(path, columns=["sample_id", "eval_set", *(k + "_probs" for k in KINDS)])
    keys = list(zip(table["eval_set"].to_pylist(), table["sample_id"].to_pylist()))
    require(len(keys) == len(set(keys)) == 14000, "Duplicate or missing sample")
    result = {"keys": keys}
    for kind in KINDS:
        arr = table[kind + "_probs"].combine_chunks()
        require(np.all(np.diff(arr.offsets.to_numpy()) == 10), "Wrong class count")
        values = arr.values.to_numpy().reshape(-1, 10)
        require(np.isfinite(values).all() and (values >= 0).all()
                and np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0), "Invalid probabilities")
        result[kind] = values
    require(np.allclose(result["combined"], .8 * result["model"] + .2 * result["knn"],
                        atol=1e-12, rtol=0), "Wrong memory mixing")
    return result


def audit(current, ref, before, labels, mia_members, metrics, mia_rows, arm):
    keys = current["keys"]
    require(keys == ref["keys"] == before["keys"] and set(keys) == set(labels), "Evaluation ID mismatch")
    if arm != "M0":
        require(np.array_equal(current["knn"], ref["knn"]), "Retained memory mismatch")
    if arm == "M3":
        require(np.array_equal(current["model"], ref["model"]), "Replay/Reference prediction mismatch")
    y = np.array([labels[k] for k in keys])
    sets = np.array([k[0] for k in keys])
    ix = {k: i for i, k in enumerate(keys)}
    expected = {}
    for kind in KINDS:
        p = current[kind]
        correct = p.argmax(axis=1) == y
        loss = -np.log(np.maximum(p[np.arange(len(y)), y], LOSS_EPSILON))
        gaps = .5 * np.abs(p - ref[kind]).sum(axis=1)
        reduction = .5 * np.abs(before[kind] - ref[kind]).sum(axis=1) - gaps
        for cohort, count in COUNTS.items():
            use = sets == cohort
            require(use.sum() == count, "Bad evaluation size")
            for metric, values in [("accuracy", correct), ("cross_entropy", loss), ("prediction_gap", gaps)]:
                expected[kind, cohort, metric, ""] = (values[use].mean(), count)
            if arm != "M0":
                expected[kind, cohort, "gap_reduction", ""] = (reduction[use].mean(), count)
            for c in np.unique(y[use]):
                group = use & (y == c)
                expected[kind, cohort, "accuracy", str(c)] = (correct[group].mean(), int(group.sum()))
    require(len(mia_rows) == len(mia_members), "MIA sample count")
    scores = []
    for selected, row in zip(mia_members, mia_rows):
        require(all(str(selected[k]) == row[k] for k in selected), "MIA sample identities")
        pos = ix[selected["eval_set"], selected["sample_id"]]
        score = math.log(max(float(current["model"][pos, y[pos]]), LOSS_EPSILON))
        require(abs(score - float(row["score"])) < 1e-10, "MIA score mismatch")
        scores.append(score)
    auc = roc_auc_score([m["membership"] for m in mia_members], scores)
    expected["model", "forget", "mia_auc", ""] = (auc, len(scores))
    data = {kind: {} for kind in KINDS}
    error, n = 0, 0
    for r in metrics:
        kind, cohort, metric, c = (r[k] for k in ("prediction_type", "eval_set", "metric_name", "class_id"))
        if r["status"] != "ready":
            require(r["value"] == "", "Unexpected unavailable metric")
            continue
        v, count = expected.pop((kind, cohort, metric, c))
        number = float(r["value"])
        require(int(r["n_samples"]) == count and math.isfinite(number)
                and abs(number - v) < 1e-10, f"Mismatch: {kind}, {cohort}, {metric}, class {c}")
        error = max(error, abs(number - v))
        n += 1
        dst = data[kind].setdefault(cohort, {"class_accuracy": [None] * 10})
        if c != "":
            dst["class_accuracy"][int(c)] = number
        else:
            dst[metric] = number
    require(not expected, "Missing metrics")
    return data, n, float(error)
