"""Evalúa los tres TDV de 100k según el punto 7 de Diagnósticos 3, desde Training-TDV."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS, ROOT, checkpoint as model_path, official_model

import argparse
import csv
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ddr.data import ImageDataset2D
from evaluate import evaluate_denoising, load_vnet
from scripts.diagnostics.plot_history import read_history

PEAKS = (5, 10, 20, 30, 50, 100, 500, 1000)
TABLE_PEAKS = (10, 50, 100)
LABELS = {"pp": "P-P uniforme 100k", "pl2": "P-L2 uniforme 100k",
          "anscombe": "G-L2 oficial 100k + Anscombe"}
SEED = 1234
SIGMA = 25.0
TRAIN_PEAK = 50.0


def write_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def export_history(checkpoints, output):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for method in ("pp", "pl2"):
        path = checkpoints[method].with_name("history.json")
        rows = [row for row in read_history(path) if row["iteration"] <= 100_000]
        if not rows or rows[-1]["iteration"] != 100_000:
            raise ValueError(f"Falta la validación de la iteración 100.000 en {path}")
        keys = ("iteration", "psnr", "T", "lambda")
        write_csv(output / f"historial_{method}.csv", keys, ([row[key] for key in keys] for row in rows))
        ax.plot([row["iteration"] for row in rows], [row["psnr"] for row in rows],
                label=LABELS[method], linewidth=1.1)
    ax.set(xlabel="Iteraciones", ylabel="PSNR de validación (dB)")
    ax.legend()
    ax.grid(alpha=.3)
    fig.savefig(output / "validation_psnr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def compare_peaks(models, dataset, args, output):
    columns = ["PSNR entrada (dB)", *LABELS.values(), "SSIM entrada",
               *(f"SSIM | {label}" for label in LABELS.values())]
    rows = []
    for peak in sorted(set(args.peaks)):
        reports = {}
        for method, (model, uses_external_scale, checkpoint_lambda) in models.items():
            print(f"{LABELS[method]} · peak {peak:g}", flush=True)
            if uses_external_scale:
                with torch.no_grad():
                    model.lmbda.fill_(checkpoint_lambda * peak / TRAIN_PEAK)
            reports[method] = evaluate_denoising(
                model, dataset, device=args.device, seed=SEED, noise_type="poisson",
                poisson_peak=peak, anscombe_mode="unbiased" if method == "anscombe" else "none",
                sigma_ref=SIGMA,
            )
        source = reports["pp"]
        for report in reports.values():
            for key in ("psnr_noisy", "ssim_noisy"):
                if not np.isclose(report[key], source[key], atol=1e-8, rtol=0):
                    raise ValueError(f"Las métricas de entrada difieren entre modelos a peak {peak:g}")
        (output / f"peak_{peak:g}.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        rows.append([peak, source["psnr_noisy"], *(reports[k]["psnr_denoised"] for k in LABELS),
                     source["ssim_noisy"], *(reports[k]["ssim_denoised"] for k in LABELS)])
    write_csv(output / "allplots.csv", ["peak", *columns], rows)
    values = np.asarray(rows)
    peaks = values[:, 0]
    for metric, offset, ylabel in (("psnr", 1, "PSNR medio (dB)"), ("ssim", 5, "SSIM medio")):
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(peaks, values[:, offset], "k--", linewidth=0.9, alpha=0.5, label="Entrada ruidosa")
        for i, label in enumerate(LABELS.values(), start=offset + 1):
            ax.plot(peaks, values[:, i], marker="o", markersize=3, linewidth=1, label=label)
        ax.set(xscale="log", xlabel="Peak Poisson", ylabel=ylabel,
               title=f"CBSD68 · {args.mode} · {metric.upper()}")
        ax.set_xticks(peaks, labels=[f"{peak:g}" for peak in peaks])
        ax.grid(alpha=.3)
        ax.legend()
        fig.savefig(output / f"allplots_{metric}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    write_csv(output / "tabla_psnr_10_50_100.csv", ["peak", *columns[:4]],
              (row[:5] for row in rows if row[0] in TABLE_PEAKS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("color", "gris"))
    parser.add_argument("--pp", type=Path)
    parser.add_argument("--pl2", type=Path)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--data", type=Path, default=DATA / "bsds500")
    parser.add_argument("--water-castle", type=Path, default=DATA / "water-castle.png")
    parser.add_argument("--polo", type=Path, default=DATA / "polo.jpg")
    parser.add_argument("--output", type=Path, default=RESULTS / "benchmark/compare_100k")
    parser.add_argument("--peaks", type=float, nargs="+", default=PEAKS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not all(np.isfinite(peak) and peak > 0 for peak in args.peaks) or not set(TABLE_PEAKS) <= set(args.peaks):
        parser.error("Los peaks deben ser positivos y finitos e incluir 10, 50 y 100")

    gray = args.mode == "gris"
    channels = 1 if gray else 3
    stem = "gray_uniform_p5_100_s0_100k" if gray else "uniform_p5_100_s0_100k"
    pp_stem = stem if gray else f"{stem}_resumable"
    official_name = f"tdv3-3-25-f32-{'gray' if gray else 'color'}.pth"
    official = official_model(official_name)
    checkpoints = {
        "pp": args.pp or model_path(f"pp_{pp_stem}", "last.pth"),
        "pl2": args.pl2 or model_path(f"pl2_{stem}", "last.pth"),
        "anscombe": args.official or official,
    }
    required = [*checkpoints.values(), args.data / "cbsd68.txt"]
    if gray:
        required += [args.water_castle, args.polo]
    else:
        required += [checkpoints[k].with_name("history.json") for k in ("pp", "pl2")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        parser.error("Archivos faltantes:\n" + "\n".join(missing))

    names = (args.data / "cbsd68.txt").read_text(encoding="utf-8").split()
    dataset = ImageDataset2D.from_root(args.data, "val", channels=channels, names=names)
    if len(dataset) != 68:
        parser.error(f"CBSD68 tiene {len(dataset)} imágenes y se esperaban 68")
    models, records = {}, []
    for method, path in checkpoints.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        iteration = checkpoint.get("iteration")
        if method != "anscombe" and iteration != 100_000:
            parser.error(f"{path} guarda la iteración {iteration}, se esperaba 100000")
        del checkpoint
        model, config = load_vnet(path, args.device)
        fidelity = "poisson" if method == "pp" else "denoise"
        if config["D"]["type"] != fidelity or config["R"]["config"]["in_channels"] != channels:
            parser.error(f"{path} debe tener fidelidad {fidelity} y {channels} canal(es)")
        scale = method == "pp" and config["D"].get("config", {}).get("peak_scaling", "none") == "none"
        models[method] = model, scale, model.lmbda.item()
        records.append(dict(label=LABELS[method], method=method, checkpoint=str(path.resolve()),
                            iteration=iteration, T=model.T.item(), lambda_checkpoint=model.lmbda.item(), S=model.S,
                            lambda_scaling="external" if scale else "internal" if method == "pp" else "unchanged"))

    output = args.output / args.mode
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(models=records, channels=channels, peaks=sorted(set(args.peaks)), seed=SEED,
                    sigma_ref=SIGMA, train_peak=TRAIN_PEAK, castle_peak=30, crop=[0, 100, 150, 150])
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    write_csv(output / "parametros_100k.csv", ("Modelo", "Iteración", "T", "lambda", "S"),
              ([r["label"], r["iteration"], r["T"], r["lambda_checkpoint"], r["S"]] for r in records[:2]))
    if not gray:
        export_history(checkpoints, output)
    compare_peaks(models, dataset, args, output)
    del models, model
    if gray:
        exporter = ROOT / "scripts/benchmark/export_castle_residuals.py"
        for name, path, crop in (("water_castle", args.water_castle, protocol["crop"]),
                                 ("polo", args.polo, [10, 230, 150, 150])):
            subprocess.run([sys.executable, str(exporter), "--comparison", str(output), "--image", str(path),
                            "--image-name", name, "--crop", *map(str, crop), "--device", args.device], check=True)
    print(f"Resultados: {output.resolve()}")


if __name__ == "__main__":
    main()
