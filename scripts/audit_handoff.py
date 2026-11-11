"""Check supplied execution evidence without running notebooks or loading weights."""
from __future__ import annotations

import csv
import argparse
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, default=ROOT / 'artifacts' / 'b_step1_public_baseline')
    args = parser.parse_args()
    handoff = args.handoff.resolve()
    checks = []

    def check(name, condition, evidence):
        checks.append({"name": name, "status": "PASS" if condition else "FAIL", "evidence": evidence})

    for line in (handoff / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        target = (handoff / relative).resolve()
        if not target.is_relative_to(handoff):
            raise ValueError("Manifest path escapes the handoff directory")
        check("sha256:" + relative, target.is_file() and sha256(target.read_bytes()) == expected, relative)

    source_commit = "901e784c4243eee541a5748a075d132c1724f5ed"
    artifacts = []
    provenance = ROOT / "ml" / "provenance"
    provenance.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(handoff / "evidence" / "project6_B_step1(1).zip") as archive:
        for source, dest in [("metrics.csv", "public_baseline_metrics.csv"), ("environment.json", "unlearning_environment.json")]:
            check("nested_copy:" + source, archive.read(source) == (handoff / "evidence" / dest).read_bytes(), "evidence/" + dest)
        environment = json.loads(archive.read("environment.json"))
        check("upstream_commit", archive.read("upstream/.git/refs/heads/main").decode().strip() == source_commit == environment["source_commit"], "evidence/project6_B_step1(1).zip::upstream/.git/refs/heads/main")
        for source in ["upstream/LICENSE", "upstream/README.md", "upstream/unlearning-CIFAR10.ipynb"]:
            data = archive.read(source)
            artifacts.append({"path": "evidence/project6_B_step1(1).zip::" + source, "bytes": len(data), "sha256": sha256(data)})
            # Fixed allowlist: never unpack executable metadata or .git from the archive.
            output = provenance / "starting-kit" / Path(source).name
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
        check("starting_kit_license", b"Apache License" in archive.read("upstream/LICENSE"), "ml/provenance/starting-kit/LICENSE")
        model = archive.read("unlearned_resnet18.pth")
        artifacts.append({"path": "evidence/project6_B_step1(1).zip::unlearned_resnet18.pth", "bytes": len(model), "sha256": sha256(model)})
        check("finetuned_checkpoint_hash", sha256(model) == "33dddc4c7f7f82e2324878d7aca938363fab2a9f45d569cdc17c81933d50520a", artifacts[-1]["path"])
        rows = list(csv.DictReader(io.StringIO(archive.read("metrics.csv").decode("utf-8"))))

    cnn = json.loads((handoff / "notebooks" / "B_step1_cnn.ipynb").read_text(encoding="utf-8"))
    cnn_text = "\n".join("".join(output.get("text", [])) for cell in cnn["cells"] for output in cell.get("outputs", []))
    check("cnn_recorded_accuracy", "54.07%" in cnn_text and "5407/10000" in cnn_text.replace(",", ""), "notebooks/B_step1_cnn.ipynb outputs")
    # These are comparisons of saved historical records, not new experimental measurements.
    expected = [("original", 0.8834, 0.5778), ("finetuned", 0.835, 0.5158), ("public_retrained", 0.8796, 0.4992)]
    check("baseline_record_count", len(rows) == 3, "evidence/public_baseline_metrics.csv")
    for name, accuracy, mia in expected:
        row = next((r for r in rows if r.get("model") == name), None)
        check("baseline_metrics:" + name, row is not None and math.isclose(float(row["test_accuracy"]), accuracy, rel_tol=0, abs_tol=1e-12) and math.isclose(float(row["mia_attack_accuracy"]), mia, rel_tol=0, abs_tol=1e-12), "evidence/public_baseline_metrics.csv")

    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "saved_public_baseline_evidence_only", "evidence_path_base": "--handoff (default artifacts/b_step1_public_baseline)", "retrained_in_this_session": False, "checks": checks, "passed": sum(c["status"] == "PASS" for c in checks), "failed": sum(c["status"] == "FAIL" for c in checks), "saved_metrics": rows, "environment": environment, "nested_artifacts": artifacts, "limitations": ["Historical CNN source commit unknown", "No fresh training or checkpoint inference performed", "MIA metric is attack accuracy, not ROC-AUC"]}
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "evidence_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Evidence audit: {report['passed']} PASS, {report['failed']} FAIL")
    return int(report["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
