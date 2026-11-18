"""저장된 집계표만 사용해 공유 가능한 정적 연구 그림을 만든다."""
import csv
import argparse
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "B_STEP3_완료자료"
FIGURES = OUT / "figures"
FONT = Path("C:/Windows/Fonts/malgun.ttf")


def rows(name):
    with (OUT / "tables" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def value_mean(items, key):
    values = [float(item[key]) for item in items if item.get(key) not in ("", None)]
    return fmean(values)


def main():
    global OUT, FIGURES
    parser = argparse.ArgumentParser(description='Render figures from saved STEP3 tables.')
    parser.add_argument('--results-dir', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.results_dir
    FIGURES = OUT / 'figures'
    FIGURES.mkdir(exist_ok=True)
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=FONT).get_name(),
                         "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white"})
    final = rows("step3_final_comparisons.csv")
    methods = ("M0", "M1", "M2", "M3")
    histories = (("early", "Early", "#167d9a"), ("late", "Late", "#df8c3e"))
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    x = np.arange(4)
    for history, label, color in histories:
        groups = [[r for r in final if r["history"] == history and r["method"] == m] for m in methods]
        offset = -0.18 if history == "early" else 0.18
        for axis, key in ((axes[0, 0], "model_forget_gap"), (axes[0, 1], "combined_forget_gap")):
            axis.bar(x + offset, [value_mean(g, key) for g in groups], width=.34, label=label, color=color)
        axes[1, 0].bar(x + offset, [100 * value_mean(g, "model_public_test_accuracy") for g in groups], width=.34, label=label, color=color)
        axes[1, 1].plot(x, [value_mean(g, "model_mia_auc") for g in groups], marker="o", color=color, label=label)
        for index, group in enumerate(groups):
            jitter = np.linspace(-.055, .055, len(group)) + (-.055 if history == "early" else .055)
            axes[1, 1].scatter(np.full(len(group), index) + jitter,
                               [float(r["model_mia_auc"]) for r in group], color=color, s=12, alpha=.45)
    for axis in axes.flat:
        axis.set_xticks(x, methods)
        axis.grid(axis="y", color="#dce4e8", linewidth=.6)
        axis.set_axisbelow(True)
    axes[0, 0].set_title("Forget Gap - CNN 단독")
    axes[0, 1].set_title("Forget Gap - 결합 예측")
    axes[1, 0].set_title("Public Test Accuracy - CNN 단독")
    axes[1, 0].set_ylabel("%")
    axes[1, 0].set_ylim(0, 100)
    axes[1, 1].set_title("Loss MIA ROC-AUC - CNN 단독")
    axes[1, 1].axhline(.5, color="#677884", linestyle="--", linewidth=1)
    axes[1, 1].set_ylim(0, 1)
    axes[0, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False)
    fig.suptitle("Step3 방법 비교: 같은 Original과 paired_original Reference", fontsize=15, fontweight="bold")
    fig.text(.5, .016, "막대/선은 이력별 8조건의 기술 평균. 점은 개별 조건. 서로 다른 조건을 독립 시드 8개로 해석하지 않음.", ha="center", fontsize=9, color="#536572")
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(FIGURES / "step3_method_comparison.png", dpi=220)
    plt.close(fig)

    timeline = rows("step3_history_timeline.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    steps = (0, 40, 100, 160, 200)
    for axis, dataset in zip(axes, ("cifar10", "svhn")):
        for history, label, color in histories:
            values = [value_mean([r for r in timeline if r["dataset_id"] == dataset and r["history"] == history
                                 and int(r["checkpoint_step"]) == step], "model_forget_gap") for step in steps]
            axis.plot(steps, values, marker="o", color=color, label=label)
        axis.set_title("CIFAR-10" if dataset == "cifar10" else "SVHN")
        axis.set_xlabel("추가 학습 Step")
        axis.set_ylabel("Forget Gap (CNN)")
        axis.set_xticks(steps)
        axis.grid(alpha=.2)
        axis.legend(frameon=False)
    fig.suptitle("학습 이력: 각 Step의 대응 Reference와 비교", fontsize=14, fontweight="bold")
    fig.text(.5, .012, "데이터셋별 시드 2개 × 시나리오 2개의 평균. 시점마다 Reference 체크포인트가 달라 Gap Reduction과 구분함.", ha="center", fontsize=9, color="#536572")
    fig.tight_layout(rect=(0, .05, 1, .92))
    fig.savefig(FIGURES / "step3_history_timeline.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    x = np.arange(3)
    for history, label, color in histories:
        groups = [[r for r in final if r["history"] == history and r["method"] == method] for method in ("M1", "M2", "M3")]
        offset = -.18 if history == "early" else .18
        means = [value_mean(group, "method_elapsed_seconds") for group in groups]
        axes[0].bar(x + offset, means, width=.34, label=label, color=color)
        for index, number in enumerate(means):
            axes[0].text(index + offset, number + .04, f"{number:.2f}", ha="center", fontsize=9)
    axes[0].set_xticks(x, ("M1", "M2", "M3"))
    axes[0].set_ylabel("초")
    axes[0].set_title("방법 함수 호출 시간: 현재 구현")
    axes[0].legend(frameon=False)
    replay = [value_mean([r for r in final if r["history"] == h and r["method"] == "M3"], "replay_seconds") for h in ("early", "late")]
    axes[1].bar(["Early: 200 updates", "Late: 40 updates"], replay, color=[histories[0][2], histories[1][2]], width=.55)
    axes[1].set_title("M3 순수 Replay 구간 시간")
    axes[1].set_ylabel("초")
    for index, number in enumerate(replay):
        axes[1].text(index, number + .008, f"{number:.3f}", ha="center", fontsize=10)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
        axis.set_ylim(bottom=0)
    fig.suptitle("비용은 측정 범위별로 분리", fontsize=14, fontweight="bold")
    fig.text(.5, .012, "호출 시간은 입력/저장/내부 검증 포함, 후속 예측·평가·공통 캐시·Reference 비용 제외. 셀 전체 경과시간이 아님.", ha="center", fontsize=9, color="#536572")
    fig.tight_layout(rect=(0, .05, 1, .92))
    fig.savefig(FIGURES / "step3_cost_comparison.png", dpi=220)
    plt.close(fig)
    print("Saved 3 standalone result figures")


if __name__ == "__main__":
    main()
