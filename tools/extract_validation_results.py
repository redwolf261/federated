#!/usr/bin/env python3
"""Extract 4 required metrics from validation run.

Previously this script hardcoded `outputs/validation_run_alpha_0.1_no_norm.log`,
which can make MOON/FedAvg convergence plots appear "very low" even if
normalized/fixed runs exist.

Use --input to choose the log file, or let this script auto-detect.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_results(input_path: Path, alpha_key: str) -> dict:
    with open(input_path, "r", encoding="utf-16") as f:
        payload = json.load(f)
    if alpha_key not in payload:
        raise KeyError(
            f"Expected top-level key '{alpha_key}' in {input_path}, got: {list(payload.keys())}"
        )
    return payload[alpha_key]


def _candidate_paths() -> list[Path]:
    # Order matters: prefer fixed/normalized if present, then no_norm.
    base = Path("outputs")
    return [
        base / "validation_run_alpha_0.1_fixed.log",
        base / "validation_run_alpha_0.1_v3.log",
        base / "validation_run_alpha_0.1_norm.log",
        base / "validation_run_alpha_0.1_no_norm.log",
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="Path to validation_run_*.log (UTF-16 JSON). If omitted, auto-detects from outputs/.",
    )
    parser.add_argument("--alpha", type=float, default=0.1, help="Alpha key used in log (default: 0.1).")
    parser.add_argument(
        "--out",
        type=str,
        default="outputs/convergence_curves.png",
        help="Output PNG path for convergence curves.",
    )
    args = parser.parse_args()

    input_path = Path(args.input) if args.input else None
    alpha_key = f"alpha_{args.alpha}"

    if input_path is None:
        for cand in _candidate_paths():
            if cand.exists():
                input_path = cand
                break
        if input_path is None:
            raise FileNotFoundError("No validation log found in outputs/. Tried: " + ", ".join(str(p) for p in _candidate_paths()))

    if not input_path.exists():
        raise FileNotFoundError(f"--input does not exist: {input_path}")

    results = _load_results(input_path=input_path, alpha_key=alpha_key)
    methods = list(results.keys())

    print("=" * 80)
    print(f"VALIDATION RESULTS ({alpha_key}, 20 rounds, 3 seeds)")
    print(f"Loaded: {input_path}")
    print("=" * 80)

    # 1. MEAN ACCURACY PER METHOD
    print("\n1. MEAN ACCURACY PER METHOD")
    print("-" * 40)
    for method in methods:
        mean_acc = results[method]["mean_accuracy"]
        print(f"  {method:12s}: {mean_acc:.4f}")

    # 2. PER-SEED VALUES
    print("\n2. PER-SEED ACCURACY VALUES")
    print("-" * 40)
    for method in methods:
        per_seed = results[method]["per_seed"]
        print(f"\n  {method}:")
        for seed in sorted(per_seed.keys()):
            seed_acc = per_seed[seed]["mean_accuracy"]
            print(f"    Seed {seed}: {seed_acc:.4f}")

    # 3. CONVERGENCE CURVES (one per method)
    print("\n3. GENERATING CONVERGENCE CURVES")
    print("-" * 40)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, method in enumerate(methods):
        ax = axes[idx]
        round_curves = results[method]["round_curves"]

        # Each row is a seed curve
        seeds = list(results[method]["per_seed"].keys())
        for seed_idx, seed in enumerate(sorted(seeds)):
            curve = round_curves[seed_idx]
            ax.plot(
                range(1, 21),
                curve,
                marker="o",
                label=f"Seed {seed}",
                linewidth=2,
                markersize=4,
            )

        ax.set_xlabel("Round", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_title(f"{method.upper()} Convergence (α={args.alpha})", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        ax.set_ylim([0, 1])

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ Saved: {out_path}")

    # 4. WORST-CLIENT ACCURACY
    print("\n4. WORST-CLIENT ACCURACY PER METHOD")
    print("-" * 40)
    for method in methods:
        worst_acc = results[method]["worst_accuracy"]
        print(f"  {method:12s}: {worst_acc:.4f}")

    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Method':<12} {'Mean Acc':<12} {'Worst-Client':<15} {'Seed Variance':<15}")
    print("-" * 80)
    for method in methods:
        mean_acc = results[method]["mean_accuracy"]
        worst_acc = results[method]["worst_accuracy"]
        per_seed = results[method]["per_seed"]
        seed_accs = [per_seed[s]["mean_accuracy"] for s in per_seed.keys()]
        variance = np.std(seed_accs)
        print(f"{method:<12} {mean_acc:.4f}         {worst_acc:.4f}         ±{variance:.4f}")

    print("\n✅ All 4 metrics extracted successfully!")
    print("   1. Mean accuracy: ✓")
    print("   2. Per-seed values: ✓")
    print("   3. Convergence curves: ✓ (saved as PNG)")
    print("   4. Worst-client accuracy: ✓")


if __name__ == "__main__":
    main()
