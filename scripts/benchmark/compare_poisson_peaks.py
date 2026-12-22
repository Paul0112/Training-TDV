"""CBSD68: fijo frente a matched sobre Poisson, con P-P o G-L2 + Anscombe unbiased."""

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
    parser.add_argument("--anscombe", choices=["none", "unbiased"], default="none")
    parser.add_argument("--sigma-ref", type=float, default=25)
    parser.add_argument("--variable-uniform", action="store_true",
                        help="El gaussiano variable uniforme se evalua sin reescalado")
    parser.add_argument("--pp-vs-gg", action="store_true",
                        help="--matched es P-P matched directo; --fixed es G-L2 con Anscombe")
    parser.add_argument("--first-matched", action="store_true",
                        help="En comparaciones P-P, --fixed contiene un modelo matched")
    parser.add_argument("--second-fixed", action="store_true",
                        help="En comparaciones P-P, --matched contiene un modelo fijo")
    parser.add_argument("--first-pl2", action="store_true",
                        help="--fixed contiene P-L2 directo, con lambda sin modificar")
    parser.add_argument("--second-pl2", action="store_true",
                        help="--matched contiene P-L2 directo, con lambda sin modificar")
    parser.add_argument("--first-label", help="Leyenda del checkpoint --fixed")
    parser.add_argument("--second-label", help="Leyenda del checkpoint --matched")
    parser.add_argument("--data", type=Path, default=DATA / "bsds500")
    parser.add_argument("--peaks", type=float, nargs="+", default=[5, 10, 20, 50, 100, 500, 1000])
    parser.add_argument("--train-peak", type=float, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=RESULTS / "benchmark/pp_fixed10k_matched10k")
    args = parser.parse_args()
    if not all(np.isfinite(s) and s > 0 for s in [*args.peaks, args.train_peak, args.sigma_ref]):
        parser.error("Peaks, train-peak y sigma-ref deben ser positivos y finitos")
    gaussian = args.anscombe == "unbiased"
    if args.first_pl2 and (gaussian or args.first_matched):
        parser.error("--first-pl2 requiere inferencia directa y no admite --first-matched")
    if args.second_pl2 and (gaussian or args.second_fixed):
        parser.error("--second-pl2 requiere inferencia directa y no admite --second-fixed")
    if (args.pp_vs_gg or args.variable_uniform) and not gaussian:
        parser.error("--pp-vs-gg y --variable-uniform requieren --anscombe unbiased")
    models = {}
    checkpoint_iterations = {}
    for label, path in [("fixed", args.fixed), ("matched", args.matched)]:
        model, config = load_vnet(path, args.device)
        dc = config["D"].get("config", {})
        is_gaussian = gaussian and not (args.pp_vs_gg and label == "matched")
        if is_gaussian:
            if config["D"]["type"] != "denoise":
                parser.error(f"{path}: Anscombe requiere fidelidad L2")
            is_matched = config.get("noise_training", {}).get("noise_type") == "gaussian"
            uniform_arm = args.variable_uniform and (args.pp_vs_gg or label == "matched")
            blind = (is_matched or uniform_arm) if args.pp_vs_gg else label == "matched"
            if is_matched != blind and not uniform_arm:
                parser.error(f"{path}: metadatos gaussianos incompatibles con --{label}")
            if blind:
                # Override explicito solo en memoria para checkpoints uniformes antiguos.
                model.noise_training = {**getattr(model, "noise_training", {}), "noise_type": "gaussian"}
        elif (args.first_pl2 and label == "fixed") or (args.second_pl2 and label == "matched"):
            if config["D"]["type"] != "denoise":
                parser.error(f"{path}: P-L2 requiere fidelidad L2")
        else:
            if config["D"]["type"] != "poisson":
                parser.error(f"{path}: se requiere fidelidad Poisson")
            relative = (label == "fixed" and args.first_matched) or (label == "matched" and not args.second_fixed)
            expected = "relative" if relative else "none"
            if dc.get("peak_scaling", "none") != expected:
                parser.error(f"{path}: --{label} requiere peak_scaling={expected}")
        models[label] = model
        checkpoint_iterations[label] = torch.load(path, map_location="cpu", weights_only=False).get("iteration")
    original_lambdas = {label: model.lmbda.detach().clone() for label, model in models.items()}
    relative_arms = {"fixed": args.first_matched and not args.first_pl2,
                     "matched": not args.second_fixed and not args.second_pl2}
    names = [s.strip() for s in (args.data / "cbsd68.txt").read_text().splitlines() if s.strip()]
    dataset = ImageDataset2D.from_root(args.data, "val", channels=3, names=names)
    if len(dataset) != 68:
        parser.error("Se requieren las 68 imagenes de CBSD68")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(fixed=str(args.fixed.resolve()), matched=str(args.matched.resolve()),
                    checkpoint_iterations=checkpoint_iterations,
                    data=str(args.data.resolve()), seed=args.seed, train_peak=args.train_peak,
                    anscombe=args.anscombe, sigma_ref=args.sigma_ref,
                    pp_vs_gg=args.pp_vs_gg, variable_uniform=args.variable_uniform,
                    pp_relative_arms=relative_arms if not gaussian else None,
                    first_label=args.first_label, second_label=args.second_label,
                    first_pl2=args.first_pl2,
                    second_pl2=args.second_pl2,
                    fixed_lambda_scale="unchanged" if gaussian or args.first_pl2 else "internal" if args.first_matched else "peak/train_peak",
                    matched_lambda_scale="unchanged" if gaussian or args.second_pl2 else "peak/train_peak" if args.second_fixed else "internal",
                    anscombe_fixed_input_scale="sigma_ref/sigma_anscombe" if gaussian else None,
                    anscombe_matched_input_scale=1 if gaussian and not args.pp_vs_gg else None,
                    peaks=sorted(set(args.peaks)), device=args.device,
                    clip_input=False, clip_output="per_arm" if args.pp_vs_gg else gaussian)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    rows = []
    for peak in protocol["peaks"]:
        reports = {}
        row = {"peak": peak}
        for label, model in models.items():
            print(f"{label}: peak={peak:g}", flush=True)
            pl2_arm = (args.first_pl2 and label == "fixed") or (args.second_pl2 and label == "matched")
            if not gaussian and not relative_arms[label] and not pl2_arm:
                with torch.no_grad():
                    model.lmbda.copy_(original_lambdas[label] * (peak / args.train_peak))
            mode = "none" if args.pp_vs_gg and label == "matched" else args.anscombe
            report = evaluate_denoising(model, dataset, noise_type="poisson",
                                       poisson_peak=peak, device=args.device, seed=args.seed,
                                       anscombe_mode=mode, sigma_ref=args.sigma_ref)
            report.update(checkpoint=str(args.fixed if label == "fixed" else args.matched),
                          iteration=checkpoint_iterations[label],
                          T=float(model.T.detach().cpu()),
                          lambda_checkpoint=float(original_lambdas[label].cpu()),
                          lambda_eval=float(model.lmbda.detach().cpu()),
                          clip_output=mode == "unbiased",
                          lambda_scale="internal" if args.pp_vs_gg and label == "matched" else "unchanged" if gaussian or pl2_arm else
                          ("internal" if relative_arms[label] else peak / args.train_peak))
            if not all(np.isfinite(r[k]) for r in report["per_image"]
                       for k in ("psnr_denoised", "ssim_denoised")):
                raise RuntimeError(f"Metricas no finitas: {label}, peak={peak}")
            reports[label] = report
            for metric in ("psnr", "ssim"):
                row[f"{label}_{metric}"] = report[f"{metric}_denoised"]
            row[f"{label}_T"] = report["T"]
            row[f"{label}_lambda_checkpoint"] = report["lambda_checkpoint"]
            print(f"  PSNR={row[f'{label}_psnr']:.4f}; SSIM={row[f'{label}_ssim']:.6f}", flush=True)
        for a, b in zip(reports["fixed"]["per_image"], reports["matched"]["per_image"]):
            if a["name"] != b["name"] or any(a[k] != b[k] for k in ("psnr_noisy", "ssim_noisy")):
                raise RuntimeError("Las observaciones de ambos modelos difieren")
        (args.output / f"peak_{peak:g}.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        rows.append(row)
        with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, ylabel in zip(axes, ("psnr", "ssim"), ("PSNR (dB)", "SSIM")):
        legends = [("fixed", "G-L2 fijo + Anscombe unbiased (reescalado)"),
                   ("matched", "G-L2 matched + Anscombe unbiased (sin reescalado)")] if gaussian else [
                   ("fixed", "P-P fijo (lambda adaptada)"), ("matched", "P-P matched (escalado interno)")]
        if gaussian:
            gg_variable = args.variable_uniform or (args.pp_vs_gg and
                          getattr(models["fixed"], "noise_training", {}).get("noise_type") == "gaussian")
            gg_name = "uniforme" if args.variable_uniform else "matched" if gg_variable else "fijo"
            if args.pp_vs_gg:
                legends = [("fixed", f"G-L2 {gg_name} + Anscombe unbiased"),
                           ("matched", "P-P matched (directo)")]
            elif args.variable_uniform:
                legends[1] = ("matched", "G-L2 uniforme + Anscombe unbiased (sin reescalado)")
        else:
            legends = [(label, "P-P matched (escalado interno)" if relative_arms[label] else
                        "P-P fijo (lambda adaptada)") for label in models]
            if args.first_pl2:
                legends[0] = ("fixed", "P-L2 fijo (lambda sin modificar)")
            if args.second_pl2:
                legends[1] = ("matched", "P-L2 (lambda sin modificar)")
        legends = [(label, (args.first_label if label == "fixed" else args.second_label) or legend)
                   for label, legend in legends]
        for label, legend in legends:
            ax.plot([r["peak"] for r in rows], [r[f"{label}_{metric}"] for r in rows], "o-", label=legend)
        if not gaussian and not all(relative_arms.values()):
            ax.axvline(args.train_peak, color="gray", linestyle=":", label="Peak de entrenamiento fijo")
        ax.set(xlabel="Peak Poisson", ylabel=ylabel, xscale="log")
        ax.set_xticks(protocol["peaks"], labels=[f"{p:g}" for p in protocol["peaks"]])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("CBSD68: P-P matched vs G-L2 + Anscombe unbiased" if args.pp_vs_gg else
                 "CBSD68: G-L2 fijo vs variable + Anscombe unbiased" if gaussian else
                 "CBSD68: comparacion P-L2" if args.first_pl2 and args.second_pl2 else
                 "CBSD68: P-L2 frente a P-P" if args.first_pl2 or args.second_pl2 else "CBSD68: comparacion P-P")
    fig.tight_layout()
    fig.savefig(args.output / "comparison_peaks.png", dpi=200)
    plt.close(fig)
    print(f"Resultados: {args.output.resolve()}")


if __name__ == "__main__":
    main()
