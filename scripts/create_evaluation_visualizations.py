"""Generate retrieval evaluation graphs from the experiment summary."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT / "results" / "retrieval_evaluation"
    / "20261203-054142" / "summary.json"
)
OUTPUT_DIR = ROOT / "docs" / "results" / "figures"


def load_results(path):
    with path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    metrics = summary["metrics"]
    labels = list(metrics.keys())

    return summary, labels, metrics


def save_mrr_chart(labels, metrics):
    values = [metrics[label]["mrr"] for label in labels]
    display_labels = [
        label.replace("/", "\n").replace("_", " ").title()
        for label in labels
    ]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(display_labels, values)

    ax.set_title("Mean Reciprocal Rank by Retrieval Configuration")
    ax.set_ylabel("Mean Reciprocal Rank")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    ax.bar_label(bars, fmt="%.3f", padding=3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mrr_comparison.png", dpi=200)
    plt.close(fig)


def save_recall_chart(labels, metrics):
    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, metric in enumerate(("recall@1", "recall@3", "recall@5")):
        values = [metrics[label][metric] for label in labels]
        bars = ax.bar(
            x + (index - 1) * width,
            values,
            width,
            label=metric.replace("@", "@"),
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    display_labels = [
        label.replace("/", "\n").replace("_", " ").title()
        for label in labels
    ]

    ax.set_title("Retrieval Recall at Different Cutoffs")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "recall_comparison.png", dpi=200)
    plt.close(fig)


def save_chunking_chart(metrics):
    methods = ("keyword", "semantic", "hybrid")
    x = np.arange(len(methods))
    width = 0.34

    fixed = [metrics[f"fixed_size/{method}"]["mrr"] for method in methods]
    section = [
        metrics[f"section_based/{method}"]["mrr"] for method in methods
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars_fixed = ax.bar(x - width / 2, fixed, width, label="Fixed-size")
    bars_section = ax.bar(x + width / 2, section, width, label="Section-based")

    ax.bar_label(bars_fixed, fmt="%.3f", padding=3)
    ax.bar_label(bars_section, fmt="%.3f", padding=3)

    ax.set_title("Chunking Strategy Comparison Using MRR")
    ax.set_ylabel("Mean Reciprocal Rank")
    ax.set_xticks(x)
    ax.set_xticklabels([method.title() for method in methods])
    ax.set_ylim(0, 1.12)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "chunking_comparison.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Generate retrieval evaluation graphs."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the retrieval summary JSON file.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Evaluation summary not found: {args.input}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary, labels, metrics = load_results(args.input)

    save_mrr_chart(labels, metrics)
    save_recall_chart(labels, metrics)
    save_chunking_chart(metrics)

    print(f"Questions evaluated: {summary['questions']}")
    print(f"Papers evaluated: {summary['papers']}")
    print(f"Graphs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
