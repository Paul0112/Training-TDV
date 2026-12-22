"""Filtra las estrellas del punto 5 y separa F(x) vs F(y) de F(x) vs F(z)."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import OUTPUT as RESULTS

import argparse
import csv
import json
import shutil
from types import SimpleNamespace

import numpy as np

from scripts.photometry.astro_relative_photometry import MODELS, measure, plt


FIELDS = {"m81": ("M81", 50), "m82": ("M82", 50), "m42": ("M42", 50),
          "gauss": ("Gaussiano", 20), "moffat": ("Moffat", 20)}
M42_IDS = {2, 5, 7, 12, 17, 19, 21, 22, 27, 33}
M42_APERTURE = [6, 8, 10]
# Elipse del disco de M82 en coordenadas desde arriba. Incluye margen para el anillo.
M82_MASK = (345, 348, 215, 95, -58)


def in_m82_disk(x, y):
    cx, cy, a, b, angle = M82_MASK
    angle = np.deg2rad(angle)
    dx, dy = x - cx, y - cy
    major = dx * np.cos(angle) + dy * np.sin(angle)
    minor = -dx * np.sin(angle) + dy * np.cos(angle)
    return (major / a)**2 + (minor / b)**2 <= 1


def prepare_selection(field, source, output):
    output.mkdir(parents=True, exist_ok=True)
    stars = output / "estrellas.csv"
    manifest = output / "seleccion.json"
    if stars.is_file() and manifest.is_file():
        return
    if stars.exists() or manifest.exists():
        raise ValueError(f"Selección incompleta en {output}; revisa estrellas.csv y seleccion.json.")
    info = json.loads((source / "seleccion.json").read_bytes())
    if field == "m42":
        info["aperture"] = M42_APERTURE
        info["revision"] = {"conservar_ids": sorted(M42_IDS)}
    elif field == "m81":
        info["revision"] = {"excluir_ids": [16, 39], "inclusive": True}
    else:
        info["revision"] = {"elipse_excluida": M82_MASK, "formato": "cx, cy, a, b, angulo_deg"}
    with (source / "estrellas.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        headings = reader.fieldnames
        rows = list(reader)
    if field == "m42" and not M42_IDS <= {int(r["id"]) for r in rows if r["usar"] == "1"}:
        raise ValueError("La selección de M42 cambió; revisa los ID antes de aplicar esta revisión.")
    for row in rows:
        id_ = int(row["id"])
        x, y = float(row["x"]), float(row["y"])
        drop = ((field == "m81" and 16 <= id_ <= 39)
                or (field == "m82" and in_m82_disk(x, y))
                or (field == "m42" and id_ not in M42_IDS))
        if drop:
            row["usar"] = "0"
    with stars.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headings)
        writer.writeheader()
        writer.writerows(rows)
    manifest.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def plot_comparison(csv_path, reference, *, title=None):
    fields = [f"F_{reference}", *(f"F_{model}" for model in MODELS)]
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = np.array([[float(row[k]) for k in fields] for row in rows])
    if not len(data):
        raise ValueError(f"No hay flujos medidos en {csv_path}")
    valid = np.isfinite(data).all(axis=1) & (data[:, 0] > 0)
    data = data[valid]
    if not len(data):
        raise ValueError(f"No hay flujos positivos en {reference} para {csv_path}")
    low, high = min(0, data.min()), 1.05 * data.max()
    reference_flux = data[:, 0]
    fit_range = np.array([reference_flux.min(), reference_flux.max()])
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for col, (ax, label) in enumerate(zip(axes, MODELS.values()), 1):
        reconstructed_flux = data[:, col]
        ax.plot([low, high], [low, high], "k--", lw=1, label="Igualdad")
        ax.scatter(reference_flux, reconstructed_flux, s=17, color="#176ba0", alpha=.8)
        if fit_range[0] < fit_range[1]:
            slope, intercept = np.polyfit(reference_flux, reconstructed_flux, 1)
            residual = reconstructed_flux - (slope * reference_flux + intercept)
            total = np.sum((reconstructed_flux - reconstructed_flux.mean())**2)
            r2 = f"{1 - np.sum(residual**2) / total:.4f}" if np.ptp(reconstructed_flux) else "—"
            ax.plot(fit_range, slope * fit_range + intercept, color="#c3422b", lw=1,
                    label=f"Lineal: m={slope:.3f}, R²={r2}")
        ax.legend(loc="upper left", fontsize=8)
        ax.set(title=label, xlabel=f"Flujo F({reference})", xlim=(low, high),
               ylim=(low, high), aspect="equal")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Flujo F(x)")
    if title:
        fig.suptitle(f"Flujo lineal · {title}", fontsize=14)
    fig.savefig(csv_path.with_name(f"flujo_x_vs_{reference}.png"), dpi=170)
    plt.close(fig)
    return len(data), np.median(data[:, 1:] / data[:, :1], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS / "astro/fotometria_revision")
    parser.add_argument("--images", type=Path, default=RESULTS / "astro/clean_poisson")
    parser.add_argument("--output", type=Path, default=RESULTS / "astro/fotometria_filtrada")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("--source y --output deben ser carpetas distintas.")

    tables = {ref: [
        f"### Mediana de F(x)/F({ref})",
        "| Campo | Peak | Estrellas | P-P | P-L2 | Anscombe |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ] for ref in ("y", "z")}
    for field, (label, peak) in FIELDS.items():
        source = args.source / field
        folder = args.output / field
        result = folder / f"peak_{peak}"
        if field in ("m81", "m82", "m42"):
            prepare_selection(field, source, folder)
            measure(SimpleNamespace(field=field, source=args.images, peak=peak), folder, plot_combined=False)
        else:
            result.mkdir(parents=True, exist_ok=True)
            for name in ("flujo_por_estrella.csv", "fotometria.json", "aperturas.png"):
                shutil.copyfile(source / f"peak_{peak}" / name, result / name)
        for ref, rows in tables.items():
            n, ratios = plot_comparison(result / "flujo_por_estrella.csv", ref)
            values = " | ".join(f"{ratio:.3f}".replace(".", ",") for ratio in ratios)
            rows.append(f"| {label} | {peak} | {n} | {values} |")
    report = "\n\n".join("\n".join(rows) for rows in tables.values()) + "\n"
    (args.output / "tabla_ratios.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
