"""Read-only package and comparison checks. Only the Python standard library is needed."""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean
import subprocess
import sys
import zipfile

REPORTS = Path(__file__).resolve().parent
ROOT = REPORTS.parent
MANIFEST = "B_reports/manifest.json"
ROOTS = {"B_reports", "step4_b_comparison", "step4_c_comparison", "step5"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8-sig"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def staged(expected):
    require(Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() == ROOT,
            "Extract the four folders at the root of the cloned repository.")
    for item in ("B_Step4", "step4_results"):
        require(bool(git("ls-tree", "HEAD", "--", item)),
                f"{item} is missing from HEAD. Create the working branch from B-STEP4.")
    delta = git("diff", "--cached", "--no-renames", "--name-status", "-z").split(b"\0")[:-1]
    before_commit = {}
    for i in range(0, len(delta), 2):
        before_commit[delta[i + 1].decode()] = delta[i].decode()
    missing = sorted(expected - set(before_commit))
    extra = sorted(set(before_commit) - expected)
    changed = sorted(k for k, v in before_commit.items() if v != "A")
    require(not (missing or extra or changed),
            f"Stage only new files in this package. Missing {missing[:5]}, extra {extra[:5]}, "
            f"non-additions {changed[:5]}.")
    rows = git("ls-files", "--stage", "-z", "--", *sorted(ROOTS)).split(b"\0")[:-1]
    found = set()
    for line in rows:
        fields, filename = line.split(b"\t", 1)
        mode, oid, stage = fields.decode().split()
        rel = filename.decode()
        if rel not in expected:
            continue
        require(stage == "0" and mode in ("100644", "100755"), "Unexpected index entry " + rel)
        raw = (ROOT / rel).read_bytes()
        digest = hashlib.sha1() if len(oid) == 40 else hashlib.sha256()
        digest.update(b"blob %d\0" % len(raw))
        digest.update(raw)
        require(digest.hexdigest() == oid, "Staged bytes differ from package " + rel)
        found.add(rel)
    require(found == expected, "The Git index is incomplete.")
    print(f"OK: {len(found)} new files in the Git index. No other changes staged.")


def results():
    require(load("step4/pairs/validation_selection.json")["winner"] == "wide_decay",
            "B2 selection mismatch")
    b3 = load("step4/ft_pair/validation_selection.json")
    require((b3["selected_settings"]["learning_rate"], b3["selected_settings"]["steps"])
            == (0.0001, 100), "B3 selection mismatch")
    selected = load("step5/selection/selection.json")
    require(selected["picks"]["all_best"] == "M4_20on_100off" and selected["candidates"] == 192
            and selected["number_eligible"] == 56, "M4 selection mismatch")
    for stage in ("v1", "selection", "first_holdout", "followup"):
        require(load("step5/" + stage + "/verification.json")["status"] == "PASS", stage)
    summary = load("step5/followup/conditions.json")
    axes = {(dataset, seed, scenario, history)
            for dataset in ("cifar10", "svhn") for seed in (21, 42)
            for scenario in ("S1", "S2") for history in ("early", "late")}
    gaps = {"M2": .1915022845785668, "M3": 0., "v1": .115590260419229,
            "v2": .09001764631417473}
    arms = {"M0", "M1", "M2", "M3", "v1", "v2", "fixed60", "rate60", "no_restore", "common_rate"}
    for name, expected in (("standard", arms), ("fresh_holdout", {"v1", "v2", "Ref"})):
        records = summary[name]
        require({r["arm"] for r in records} == expected, name + " missing arms")
        for arm in sorted(expected):
            rows = [r for r in records if r["arm"] == arm]
            keys = {(r["dataset"], r["seed"], r["scenario"], r["history"]) for r in rows}
            require(len(rows) == len(axes) and keys == axes, name + " duplicate/missing cases " + arm)
            if name == "standard" and arm in gaps:
                value = mean(r["data"]["model"]["forget"]["prediction_gap"] for r in rows)
                require(math.isclose(value, gaps[arm], abs_tol=1e-10), arm + " Gap mismatch")
                print(f"  {arm:<3}  mean CNN Forget Gap = {value:.5f}")
            if name == "fresh_holdout" and arm != "Ref":
                for dataset, val in {"cifar10": {"v1": .62975, "v2": .63775},
                                     "svhn": {"v1": .78275, "v2": .78175}}.items():
                    value = mean(r["data"]["model"]["accuracy"] for r in rows if r["dataset"] == dataset)
                    require(math.isclose(value, val[arm], abs_tol=1e-10), dataset + " accuracy mismatch")
    print("OK: Validation choices, saved audits, 16 cases by arm and summary statistics.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true",
                        help="Check the proposed additions before the first commit.")
    args = parser.parse_args()
    entries = load("manifest.json")["files"]
    workbook_count = 0
    for name, expected in entries.items():
        posix = PurePosixPath(name)
        require(posix.parts and posix.parts[0] in ROOTS and ".." not in posix.parts
                and "\\" not in name and ":" not in name, "Unsafe path " + name)
        file = ROOT / name
        require(ROOT in file.resolve().parents and not file.is_symlink(), "Invalid file " + name)
        raw = file.read_bytes()
        require(len(raw) == expected["bytes"] and hashlib.sha256(raw).hexdigest()
                == expected["sha256"], "Changed file " + name)
        if file.suffix == ".xlsx":
            with zipfile.ZipFile(file) as book:
                require("xl/workbook.xml" in book.namelist() and book.testzip() is None,
                        "Damaged workbook " + name)
            workbook_count += 1
    require(workbook_count == 6, "Expected six workbooks.")
    print(f"OK: {len(entries)} SHA-256 checks and 6 workbook archives.")
    results()
    if args.staged:
        staged(set(entries) | {MANIFEST})
    print("PASS (package and saved results only, no training or label access)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
