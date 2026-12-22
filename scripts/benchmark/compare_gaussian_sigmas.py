"""CBSD68: G-L2 fijo reescalado frente a G-L2 matched ciego, con ruido gaussiano."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS

import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import evaluate_denoising, load_vnet
from ddr.data import ImageDataset2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, required=True)
    parser.add_argument("--matched", type=Path, required=True)
    parser.add_argument("--first-label", default="G-L2 fijo (reescalado)")
    parser.add_argument("--second-label", help="Leyenda del segundo checkpoint")
    parser.add_argument("--variable-uniform", action="store_true",
                        help="El segundo checkpoint es gaussiano uniforme: evaluar sin reescalado aunque no tenga metadatos matched")
    parser.add_argument("--data", type=Path, default=DATA / "bsds500")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[5, 10, 15, 25, 35, 50, 75, 100])
    parser.add_argument("--sigma-ref", type=float, default=25)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=RESULTS / "benchmark/gaussian_fixed5k_matched10k")
    args = parser.parse_args()
    if not all(np.isfinite(s) and s > 0 for s in [*args.sigmas, args.sigma_ref]):
        parser.error("Sigmas y sigma-ref deben ser positivos y finitos")
    models = {}
    for label, path in [("fixed", args.fixed), ("matched", args.matched)]:
        model, config = load_vnet(path, args.device)
        if config["D"]["type"] != "denoise":
            parser.error(f"{path}: se requiere fidelidad L2")
        is_matched = config.get("noise_training", {}).get("noise_type") == "gaussian"
        if is_matched != (label == "matched") and not (label == "matched" and args.variable_uniform):
            parser.error(f"{path}: metadatos noise_training incompatibles con --{label}")
        models[label] = model
    names = [s.strip() for s in (args.data / "cbsd68.txt").read_text().splitlines() if s.strip()]
    dataset = ImageDataset2D.from_root(args.data, "val", channels=3, names=names)
    if len(dataset) != 68:
        parser.error("Se requieren las 68 imagenes de CBSD68")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(fixed=str(args.fixed.resolve()), matched=str(args.matched.resolve()),
                    data=str(args.data.resolve()), seed=args.seed, sigma_ref=args.sigma_ref,
                    fixed_scale="sigma_ref/sigma", matched_scale=1,
                    variable_protocol="uniform" if args.variable_uniform else "matched",
                    first_label=args.first_label, second_label=args.second_label,
                    sigmas=sorted(set(args.sigmas)), device=args.device,
                    clip_input=False, clip_output=False)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows = []
    for sigma in protocol["sigmas"]:
        reports = {}
        row = {"sigma": sigma}
        for label, model in models.items():
            print(f"{label}: sigma={sigma:g}", flush=True)
            # sigma_ref=sigma fuerza escala 1 tambien en checkpoints ciegos antiguos
            # que no guardaban noise_training. No se modifica el checkpoint.
            reference = sigma if label == "matched" else args.sigma_ref
            report = evaluate_denoising(model, dataset, sigma=sigma, sigma_ref=reference,
                                       noise_type="gaussian", device=args.device, seed=args.seed)
            if not all(np.isfinite(r[k]) for r in report["per_image"]
                       for k in ("psnr_denoised", "ssim_denoised")):
                raise RuntimeError(f"Metricas no finitas: {label}, sigma={sigma}")
            reports[label] = report
            for metric in ("psnr", "ssim"):
                row[f"{label}_{metric}"] = report[f"{metric}_denoised"]
            print(f"  PSNR={row[f'{label}_psnr']:.4f}; SSIM={row[f'{label}_ssim']:.6f}", flush=True)
        for a, b in zip(reports["fixed"]["per_image"], reports["matched"]["per_image"]):
            if a["name"] != b["name"] or any(a[k] != b[k] for k in ("psnr_noisy", "ssim_noisy")):
                raise RuntimeError("Las observaciones de ambos modelos difieren")
        (args.output / f"sigma_{sigma:g}.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        rows.append(row)
        with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, ylabel in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        variable_name = "uniforme" if args.variable_uniform else "matched"
        for label, legend in [("fixed", args.first_label), ("matched", args.second_label or f"G-L2 {variable_name} (sin reescalado)")]:
            ax.plot([r["sigma"] for r in rows], [r[f"{label}_{metric}"] for r in rows], "o-", label=legend)
        ax.axvline(args.sigma_ref, color="gray", linestyle=":", label="Sigma de entrenamiento fijo")
        ax.set(xlabel=r"$\sigma$ gaussiano (escala 0–255)", ylabel=ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("CBSD68: generalizacion a niveles de ruido gaussiano")
    fig.tight_layout()
    fig.savefig(args.output / "comparison_sigmas.png", dpi=200)
    plt.close(fig)
    print(f"Resultados: {args.output.resolve()}")


if __name__ == "__main__":
    main()
