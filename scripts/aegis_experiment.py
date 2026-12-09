"""Aegis 2.0 응용 실험 실행 (명세서 Step 5). 자세한 규칙은 backend/aegis.py 맨 위 설명을 보세요.

    python scripts/aegis_experiment.py --seeds 21 42

결과: data/aegis/seed<N>/aegis_split.csv (사용한 텍스트·라벨·출처), artifacts/aegis/seed<N>/{result.json, metrics.csv,
      checkpoints.pt}, artifacts/aegis/summary.csv (시드별 모든 행)
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
import aegis  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[21, 42])
    args = p.parse_args(argv)
    rows = []
    for seed in args.seeds:
        res = aegis.run(seed)
        rows += res["rows"]
        print(f"seed {seed}: 데이터 검사 {res['data_checks']}")
        for r in res["rows"]:
            print(f"  {r['history']:5s} {r['method']}: test Macro-F1 {r['test_macro_f1']} · Unsafe Recall "
                  f"{r['test_unsafe_recall']} · Safe FPR {r['test_safe_fpr']} · Gap(F) {r['gap_forget']} · "
                  f"MIA {r['mia_auc']}")
    out = aegis.ART_OUT / "summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
