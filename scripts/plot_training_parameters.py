"""Grafica T y lambda registrados en history.json frente a iteraciones."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_training_history import read_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Un .pth de la corrida; lee history.json contiguo sin cargar pesos")
    parser.add_argument("--label", help="Titulo de la figura")
    parser.add_argument("--output", type=Path, required=True, help="Carpeta de salida")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint no encontrado: {args.checkpoint}")
    history_path = args.checkpoint.parent / "history.json"
    rows = read_history(history_path)
    for row in rows:
        for key in ("T", "lambda"):
            if key not in row or not isinstance(row[key], (int, float)) or not np.isfinite(row[key]):
                parser.error(f"Parametro {key} ausente o no finito en iteracion {row['iteration']}")
    label = args.label or args.checkpoint.parent.name
    args.output.mkdir(parents=True, exist_ok=True)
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
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Guardados {len(rows)} puntos: {args.output.resolve() / 'training_parameters.png'}")


if __name__ == "__main__":
    main()
