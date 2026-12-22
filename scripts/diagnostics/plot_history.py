"""Grafica el PSNR, T y lambda del entrenamiento registrado en history.json junto al checkpoint."""

from pathlib import Path


import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



def read_history(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("history.json debe ser una lista no vacia")
    iterations = [r["iteration"] for r in rows]
    values = [r["psnr"] for r in rows]
    if not all(isinstance(i, int) and i > 0 for i in iterations):
        raise ValueError("Iteraciones invalidas")
    if any(b <= a for a, b in zip(iterations, iterations[1:])):
        raise ValueError("Las iteraciones deben estar ordenadas y no repetidas")
    if not np.isfinite(values).all():
        raise ValueError("PSNR no finito")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Ruta al checkpoint o a history.json de la corrida")
    parser.add_argument("--label", default=None)
    parser.add_argument("--output", type=Path, required=True, help="Carpeta de salida")
    parser.add_argument("--metric", choices=["psnr", "parameters", "both"], default="psnr")
    args = parser.parse_args()
    path = args.checkpoint.parent / "history.json"
    rows = read_history(path)
    label = args.label or args.checkpoint.parent.name
    args.output.mkdir(parents=True, exist_ok=True)
    if args.metric != "psnr":
        parameters(args, path, rows, label)
    if args.metric != "parameters":
        psnr(args, path, rows, label)


def psnr(args, path, rows, label):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot([r["iteration"] for r in rows], [r["psnr"] for r in rows], "o-", markersize=3, linewidth=1.2)
    ax.set(title=label, xlabel="Iteraciones", ylabel="PSNR de validación (dB)")
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(args.output / "validation_psnr.png", dpi=200)
    plt.close(fig)
    with (args.output / "validation_psnr.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["iteration", "psnr"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("iteration", "psnr")} for row in rows)
    (args.output / "protocol.json").write_text(json.dumps(dict(
        checkpoint=str(args.checkpoint.resolve()), history=str(path.resolve()), label=label,
        points=len(rows), first_iteration=rows[0]["iteration"], last_iteration=rows[-1]["iteration"],
        metric="PSNR de validacion registrado, sin suavizado ni interpolacion",
        note="Se grafica todo history.json de la corrida, aunque el checkpoint seleccionado sea anterior"), indent=2), encoding="utf-8")
    print(f"Guardados {len(rows)} puntos: {args.output.resolve() / 'validation_psnr.png'}")


def parameters(args, history_path, rows, label):
    for row in rows:
        for key in ("T", "lambda"):
            if key not in row or not isinstance(row[key], (int, float)) or not np.isfinite(row[key]):
                raise ValueError(f"Parametro {key} ausente o no finito en iteracion {row['iteration']}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    iterations = [row["iteration"] for row in rows]
    for ax, key, ylabel in zip(axes, ("T", "lambda"), ("T aprendido", "λ aprendida")):
        ax.plot(iterations, [row[key] for row in rows], "o-", markersize=3, linewidth=1.2)
        ax.set(xlabel="Iteraciones", ylabel=ylabel)
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.grid(alpha=.3)
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(args.output / "training_parameters.png", dpi=200)
    plt.close(fig)
    with (args.output / "training_parameters.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["iteration", "T", "lambda"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in ("iteration", "T", "lambda")} for row in rows)
    protocol = dict(checkpoint=str(args.checkpoint.resolve()), history=str(history_path.resolve()),
                    label=label, points=len(rows), first_iteration=iterations[0], last_iteration=iterations[-1],
                    parameters="T y lambda aprendidos, sin escalado de inferencia por peak",
                    note="Todo el historial registrado, sin suavizado; la frecuencia es la de evaluacion, no cada paso de Adam")
    (args.output / "parameters_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Guardados {len(rows)} puntos: {args.output.resolve() / 'training_parameters.png'}")


if __name__ == "__main__":
    main()
