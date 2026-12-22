"""Grafica F(x)/F(y) y F(x)/F(z) por brillo desde un CSV de fotometría."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {"F_x_pp": "P-P 100k", "F_x_pl2": "P-L2 100k", "F_x_anscombe": "TDV + Anscombe"}


def plot_ratios(path, reference, title):
    columns = (f"F_{reference}", *MODELS)
    with path.open(encoding="utf-8", newline="") as stream:
        table = csv.DictReader(stream)
        values = np.array([[float(row[column]) for column in columns] for row in table],
                          dtype=float).reshape(-1, len(columns))
    data = values[np.isfinite(values).all(axis=1) & (values[:, 0] > 0)]
    if len(data) < 4:
        raise ValueError(f"Se necesitan al menos cuatro estrellas con F({reference}) positivo y flujos finitos.")
    flux = data[:, 0]
    ratios = data[:, 1:] / flux[:, None]
    groups = np.array_split(np.argsort(flux, kind="stable"), 4)
    centers = [np.median(flux[group]) for group in groups]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.6), sharex=True, sharey=True, layout="constrained")
    for col, (ax, model) in enumerate(zip(axes, MODELS.values())):
        ax.axhline(1, color="#333333", ls="--", lw=1, label="Flujo conservado")
        ax.scatter(flux, ratios[:, col], s=15, alpha=.45, color="#236d9b", label="Estrellas")
        p25, median, p75 = np.array([
            np.percentile(ratios[group, col], (25, 50, 75)) for group in groups
        ]).T
        ax.errorbar(centers, median, yerr=[median - p25, p75 - median],
                    color="#a64015", marker="D", linestyle="-", linewidth=1.3,
                    markersize=4.5, capsize=3, label="Mediana e intervalo 25–75 %")
        ax.set(title=model, xlabel=f"Flujo de referencia F({reference})", xscale="log")
        ax.set_yscale("symlog", linthresh=2, linscale=1)
        ax.set_yticks([-5, -2, -1, 0, .5, 1, 2, 5, 10, 20],
                      labels=["−5", "−2", "−1", "0", "0,5", "1", "2", "5", "10", "20"])
        ax.set_ylim(min(-.25, ratios.min() * 1.07), max(1.15, ratios.max() * 1.07))
        ax.grid(alpha=.2)
    axes[0].set_ylabel(f"F(x) / F({reference})")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"{title} · {len(data)} estrellas", fontsize=14)
    output = path.with_name(f"ratio_x_sobre_{reference}_por_brillo.png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"F(x)/F({reference}): {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--title", default="Flujo relativo por brillo")
    parser.add_argument("--reference", choices=("y", "z"), nargs="+", default=("y", "z"))
    args = parser.parse_args()
    for reference in args.reference:
        plot_ratios(args.csv, reference, args.title)
