"""Plot training-curves PNGs from history_*.json files (used by all tasks)."""

from __future__ import annotations
import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True, help="path to history_<exp>.json")
    ap.add_argument("--output", required=True, help="output png")
    ap.add_argument("--title", default="Training curve")
    args = ap.parse_args()

    with open(args.history) as f:
        hist = json.load(f)

    plt.figure(figsize=(8, 5))
    for k, v in hist.items():
        if not isinstance(v, list) or not v or not isinstance(v[0], (int, float)):
            continue
        plt.plot(range(1, len(v) + 1), v, marker="o", label=k)
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(True, alpha=0.3)
    plt.title(args.title); plt.tight_layout()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    plt.savefig(args.output, dpi=150)
    print(f"[plot_history] wrote {args.output}")


if __name__ == "__main__":
    main()
