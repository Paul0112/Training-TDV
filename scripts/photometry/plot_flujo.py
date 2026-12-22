"""Grafica F(x)/F(y) y F(x)/F(z) por brillo desde un CSV de fotometría."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tdv_paths import OUTPUT as RESULTS
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {"F_x_pp": "P-P 100k", "F_x_pl2": "P-L2 100k", "F_x_anscombe": "TDV + Anscombe"}


def plot_ratios(path, reference, title, output_dir=None):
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
    output = (output_dir or path.parent) / (f"ratio_x_sobre_{reference}_por_brillo.png")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"F(x)/F({reference}): {output}")


def plot_magnitudes(path, reference, title, output_dir=None):
    columns = (f"F_{reference}", *MODELS)
    with path.open(encoding="utf-8", newline="") as stream:
        table = csv.DictReader(stream)
        fluxes = np.array([[float(row[key]) for key in columns] for row in table]).reshape(-1, len(columns))

    pairs = []
    for i in range(1, len(columns)):
        flux = fluxes[:, [0, i]]
        valid = np.all(np.isfinite(flux) & (flux > 0), axis=1)
        pairs.append(-2.5 * np.log10(flux[valid]))
    plotted = np.concatenate(pairs)
    if not len(plotted):
        raise ValueError(f"No hay pares de flujos positivos para F({reference}) en {path}")
    low, high = plotted.min(), plotted.max()
    pad = max(.2, (high - low) * .04)
    limits = (high + pad, low - pad)

    fig, axes = plt.subplots(1, 3, figsize=(11.7, 4.8), sharex=True, sharey=True, layout="constrained")
    for ax, label, pair in zip(axes, MODELS.values(), pairs):
        m_ref, m_x = pair.T
        ax.plot(limits, limits, "k--", lw=1, label="Igualdad")
        ax.scatter(m_ref, m_x, s=19, alpha=.68, color="#236d9b")
        if len(pair) >= 2 and np.ptp(m_ref) > 0:
            slope, intercept = np.polyfit(m_ref, m_x, 1)
            fitted = slope * m_ref + intercept
            total = np.sum((m_x - m_x.mean()) ** 2)
            r2 = f"{1 - np.sum((m_x - fitted) ** 2) / total:.3f}" if total > 0 else "—"
            domain = np.array([m_ref.min(), m_ref.max()])
            ax.plot(domain, slope * domain + intercept, color="#ad431c", lw=1.05,
                    label=f"Pend. {slope:.3f} · R² {r2}")
        ax.set_title(f"{label} · {len(pair)}/{len(fluxes)} estrellas", fontsize=11, pad=8)
        ax.set(xlabel=f"Magnitud instrumental m({reference})", xlim=limits, ylim=limits, aspect="equal")
        ax.grid(alpha=.22)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Magnitud instrumental m(x)")
    heading = r"Magnitud instrumental $m=-2{,}5\log_{10}(F)$"
    fig.suptitle(f"{heading} · {title}" if title else heading, fontsize=14)
    output = (output_dir or path.parent) / (f"magnitud_x_vs_{reference}.png")
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    print(f"{output} · estrellas por modelo: {', '.join(str(len(pair)) for pair in pairs)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Grafica cocientes de flujo y magnitudes por estrella")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--reference", choices=("y", "z"), nargs="+", default=("y", "z"))
    parser.add_argument("--kind", choices=("ratios", "magnitudes", "both"), default="both")
    parser.add_argument("--output", type=Path, default=RESULTS / "astro/flujo")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for ref in args.reference:
        if args.kind != "magnitudes":
            plot_ratios(args.csv, ref, args.title or "Flujo relativo por brillo", args.output)
        if args.kind != "ratios":
            plot_magnitudes(args.csv, ref, args.title, args.output)
