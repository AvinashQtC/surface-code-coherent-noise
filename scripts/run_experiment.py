"""Compute exact logical failure rates for d = 3, 5 and write results/ (CSV + figures)."""
import csv
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sccoh.surface_code import rotated_surface_code
from sccoh.enumerator import coset_weight_counts
from sccoh.noise import coherent_class_probs, twirled_class_probs, failure_rate, optimal_failure_rate
from sccoh.decoders import mwpm_recovery_classes

OUT = Path(__file__).resolve().parents[1] / "results"
DISTANCES = (3, 5)
P_GRID = np.logspace(-3, np.log10(0.2), 60)      # physical Z-error probability p = sin^2 θ


def main():
    OUT.mkdir(exist_ok=True)
    rows, curves = [], {}
    for d in DISTANCES:
        code = rotated_surface_code(d)
        counts = coset_weight_counts(code, cache_dir=None)
        _, rec = mwpm_recovery_classes(code)
        for p in P_GRID:
            theta = float(np.arcsin(np.sqrt(p)))
            coh = coherent_class_probs(counts, theta)
            tw = twirled_class_probs(counts, theta)
            r = dict(d=d, p=p, theta=theta,
                     coherent_mwpm=failure_rate(coh, rec), twirled_mwpm=failure_rate(tw, rec),
                     coherent_optimal=optimal_failure_rate(coh), twirled_optimal=optimal_failure_rate(tw))
            rows.append(r)
        curves[d] = {k: np.array([r[k] for r in rows if r["d"] == d]) for k in rows[0] if k != "d"}

    with open(OUT / "logical_failure_rates.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    colors = {3: "#1f77b4", 5: "#d62728"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for d in DISTANCES:
        c = curves[d]
        ax1.loglog(c["p"], c["coherent_mwpm"], "-", color=colors[d], label=f"d={d}, coherent")
        ax1.loglog(c["p"], c["twirled_mwpm"], "--", color=colors[d], label=f"d={d}, Pauli-twirled")
        ax2.semilogx(c["p"], c["coherent_mwpm"] / c["twirled_mwpm"], "-", color=colors[d], label=f"d={d}, MWPM")
        ax2.semilogx(c["p"], c["coherent_optimal"] / c["twirled_optimal"], ":", color=colors[d], label=f"d={d}, optimal decoder")
    ax1.loglog(P_GRID, P_GRID, color="0.6", lw=0.8, label="physical rate p")
    ax1.set(xlabel="physical error probability p = sin²θ", ylabel="logical failure probability",
            title="MWPM decoding, exact (no sampling)")
    ax1.legend(fontsize=8)
    ax2.axhline(1, color="0.6", lw=0.8)
    ax2.set(xlabel="physical error probability p = sin²θ", ylabel="coherent / twirled",
            title="How much the Pauli twirl underestimates")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "coherent_vs_twirled.png", dpi=150)

    for d in DISTANCES:
        c = curves[d]
        i = int(np.argmin(np.abs(c["p"] - 1e-3)))
        print(f"d={d} p={c['p'][i]:.1e}: coherent {c['coherent_mwpm'][i]:.3e}, "
              f"twirled {c['twirled_mwpm'][i]:.3e}, ratio {c['coherent_mwpm'][i]/c['twirled_mwpm'][i]:.2f}; "
              f"optimal ratio {c['coherent_optimal'][i]/c['twirled_optimal'][i]:.2f}")


if __name__ == "__main__":
    main()
