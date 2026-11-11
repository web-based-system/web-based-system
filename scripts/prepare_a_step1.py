"""Prepare one A data job; paths are resolved from the repository working directory."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline import prepare_data, ProjectError

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        inputs = json.loads(args.inputs.read_text(encoding="utf-8")) if args.inputs else {}
        result = prepare_data(config, inputs, args.output, lambda event: print(json.dumps(event), file=sys.stderr))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        error = exc.as_dict() if isinstance(exc, ProjectError) else {"code": "INVALID_INPUT", "message": str(exc)}
        print(json.dumps({"status": "FAIL", "error": error}, ensure_ascii=False), file=sys.stderr)
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
