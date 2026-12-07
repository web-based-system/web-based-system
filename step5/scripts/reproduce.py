"""Regenerate STEP5 image comparisons from the saved STEP4 inputs, or audit a completed run."""
import os
import subprocess
import sys
from pathlib import Path


def main():
    experiment = Path(__file__).resolve().parents[1]
    results = experiment / "results"
    env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONIOENCODING": "utf-8"}
    for script, receipt in [("select_policy.py", "validation_selection.json"),
                            ("compare.py", "completion.json"), ("verify.py", None)]:
        if receipt and (results / receipt).is_file():
            print("Reusing", receipt, "subject to hash and metric checks", flush=True)
            continue
        subprocess.run([sys.executable, "-B", str(experiment / script)], env=env, check=True)


if __name__ == "__main__":
    main()
