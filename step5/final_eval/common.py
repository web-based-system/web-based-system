"""Local experiment stages. A successful stage commits its outputs and hashes together."""
import csv
import json
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
ROOT = HERE / "results"
sys.path.insert(0, str(WORK / "step4_b_comparison/source"))
from contracts.step2 import file_sha256, sha256_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def now():
    return datetime.now(timezone.utc).isoformat()


def rel(path):
    return path.relative_to(WORK).as_posix()


def require(condition, message):
    if not condition:
        raise ValueError(message)


CFG = read(HERE / "config.json")
DATA = ROOT / "data"
TEXT = ROOT / "text"
KINDS = ("model", "knn", "combined")


def verify(name, private=False):
    root = ROOT / name
    receipt = read(root / "receipt.json")
    require(receipt["config_hash"] == file_sha256(HERE / "config.json"), "Settings changed since " + name)
    for filename, digest in receipt["files"].items():
        if not private and filename.startswith("private/"):
            continue
        require(file_sha256(root / filename) == digest, "File digest mismatch: " + filename)
    return receipt


@contextmanager
def stage(name):
    root = ROOT / name
    require(not root.exists(), "Stage already committed: " + name)
    ROOT.mkdir(exist_ok=True)
    started = now()
    timer = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        out = Path(scratch) / name
        out.mkdir()
        yield out
        files = {f.relative_to(out).as_posix(): file_sha256(f) for f in sorted(out.rglob("*")) if f.is_file()}
        receipt = dict(stage=name, started=started, completed=now(), seconds=time.perf_counter()-timer,
                       config_hash=file_sha256(HERE / "config.json"), files=files)
        save(out / "receipt.json", receipt)
        out.rename(root)
    print(name, "complete", receipt["completed"], len(files), "files", flush=True)
