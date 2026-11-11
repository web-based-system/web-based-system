import csv
import hashlib
import json
from pathlib import Path
from .errors import ProjectError

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")

def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def read_csv(path, fields):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ProjectError("INVALID_COLUMNS", "Unexpected CSV columns", {"path": str(path), "expected": fields})
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ProjectError("INVALID_ROWS", "Missing or extra CSV cell")
        return rows

def confined(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or "\\" in relative or ":" in relative or relative.startswith("/"):
        raise ProjectError("UNSAFE_PATH", "Expected portable relative artifact path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ProjectError("UNSAFE_PATH", "Artifact escapes its data root")
    return path
