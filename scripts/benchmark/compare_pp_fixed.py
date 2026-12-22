"""Compara checkpoints TDV color sobre un barrido de ruido Poisson sintético."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA

import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from evaluate import load_vnet, evaluate_denoising, tensor_ssim
from ddr.data import IMAGE_LOADERS, ImageDataset2D, add_poisson_noise, psnr
from ddr.poisson_methods import denoise_anscombe


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--variable", action="store_true", help="Comparar P-P variables con escalado interno por peak")
    parser.add_argument("--methods", nargs="+", choices=["pp", "pl2", "anscombe"],
                        help="Metodo por checkpoint, en el mismo orden; Anscombe usa inversa unbiased")
    parser.add_argument("--sigma-ref", type=float, default=25)
    parser.add_argument("--train-peak", type=float, default=50)
    parser.add_argument("--peaks", type=float, nargs="+", default=[5, 10, 20, 30, 50, 100, 500, 1000])
    parser.add_argument("--data", type=Path, default=DATA / "bsds500")
    parser.add_argument("--image-dir", type=Path, help="Carpeta plana de referencias RGB en lugar de CBSD68")
    parser.add_argument("--castle-image", type=Path, help="Imagen opcional para exportar un ejemplo con recorte")
    parser.add_argument("--castle-peak", type=float, default=30)
    parser.add_argument("--crop", type=int, nargs=4, default=[0, 100, 150, 150], help="top left height width")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.methods and (len(args.methods) != len(args.checkpoints) or args.variable):
        parser.error("--methods requiere un metodo por checkpoint y no combina --variable")
    if not all(np.isfinite(p) and p > 0 for p in [args.train_peak, args.castle_peak, args.sigma_ref, *args.peaks]):
        parser.error("Peaks positivos y finitos requeridos")
    if args.labels is not None and (len(args.labels) != len(args.checkpoints) or len(set(args.labels)) != len(args.labels)):
        parser.error("Se requiere una etiqueta distinta por checkpoint")
    for path in args.checkpoints:
        if not path.is_file():
            parser.error(f"No se encuentra el checkpoint: {path}")
    if args.image_dir is not None:
        if not args.image_dir.is_dir():
            parser.error(f"No se encuentra la carpeta de referencias: {args.image_dir}")
        files = sorted(p for p in args.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_LOADERS)
        if not files:
            parser.error("No hay imagenes compatibles en --image-dir")
        dataset = ImageDataset2D(files, channels=3)
        dataset_name = args.image_dir.parent.name if args.image_dir.name == "clean" else args.image_dir.name
    else:
        names = [s.strip() for s in (args.data / "cbsd68.txt").read_text().splitlines() if s.strip()]
        dataset = ImageDataset2D.from_root(args.data, "val", channels=3, names=names)
        if len(dataset) != 68:
            parser.error("Se requieren las 68 imagenes de CBSD68")
        dataset_name = "CBSD68"

    args.output.mkdir(parents=True, exist_ok=True)
    if args.castle_image is not None:
        with Image.open(args.castle_image) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        clean = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)[None]))
        top, left, height, width = args.crop
        if min(top, left) < 0 or min(height, width) < 7 or top + height > pixels.shape[0] or left + width > pixels.shape[1]:
            parser.error("Crop fuera de la imagen o menor que 7x7")
        region = (slice(None), slice(None), slice(top, top + height), slice(left, left + width))
        noisy = add_poisson_noise(clean, args.castle_peak, torch.Generator().manual_seed(args.seed))
        crop_dir = args.output / "water_castle" / f"peak_{args.castle_peak:g}"
        crop_dir.mkdir(parents=True, exist_ok=True)
        panels = [("Limpio", clean, None), (f"Degradado (peak {args.castle_peak:g})", noisy, psnr(noisy[region], clean[region]))]
    rows, records, used_labels = [], [], set()
    for index, path in enumerate(args.checkpoints):
        model, config = load_vnet(path, args.device)
        if config["R"]["config"]["in_channels"] != 3:
            parser.error(f"Se requiere un checkpoint RGB (3 canales): {path}")
        dc = config["D"].get("config", {})
        method = args.methods[index] if args.methods else "pp"
        if config["D"]["type"] != ("poisson" if method == "pp" else "denoise"):
            parser.error(f"Fidelidad incompatible con metodo {method}: {path}")
        relative = method == "pp" and dc.get("peak_scaling", "none") == "relative"
        if args.methods is None and relative != args.variable:
            parser.error(f"Revisar --variable y peak_scaling: {path}")
        adapt_lambda = method == "pp" and not relative
        anscombe = "unbiased" if method == "anscombe" else "none"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        iteration = checkpoint.get("iteration")
        prefix = ("G-L2 + Anscombe" if method == "anscombe" else "P-L2" if method == "pl2" else
                  "P-P variable" if relative else "P-P fijo")
        label = args.labels[index] if args.labels else f"{prefix} {iteration / 1000:g}k" if iteration is not None else path.parent.name
        if label in used_labels:
            parser.error("Etiquetas repetidas; especificar --labels")
        used_labels.add(label)
        initial_lambda = model.lmbda.detach().clone()
        record = dict(label=label, checkpoint=str(path.resolve()), iteration=iteration,
                      method=method, clip_output=method == "anscombe",
                      lambda_scaling="internal" if relative else "peak/train_peak" if adapt_lambda else "unchanged",
                      T=float(model.T), lambda_checkpoint=float(initial_lambda), S=model.S)
        for peak in sorted(set(args.peaks)):
            print(f"{label}: peak={peak:g}", flush=True)
            if adapt_lambda:
                model.lmbda.copy_(initial_lambda * (peak / args.train_peak))
            report = evaluate_denoising(model, dataset, noise_type="poisson", poisson_peak=peak,
                                       device=args.device, seed=args.seed, anscombe_mode=anscombe, sigma_ref=args.sigma_ref)
            if not all(np.isfinite(r[k]) for r in report["per_image"] for k in ("psnr_denoised", "ssim_denoised")):
                raise RuntimeError(f"Metricas no finitas: {label}, peak {peak}")
            rows.append(dict(model=label, iteration=iteration, peak=peak, psnr=report["psnr_denoised"], ssim=report["ssim_denoised"],
                             psnr_noisy=report["psnr_noisy"], ssim_noisy=report["ssim_noisy"],
                             T=record["T"], lambda_checkpoint=record["lambda_checkpoint"],
                             lambda_eval=float(model.lmbda) * (peak / model.peak_reference) if relative else float(model.lmbda)))
            (args.output / f"model_{index + 1}_peak_{peak:g}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.castle_image is not None:
            if adapt_lambda:
                model.lmbda.copy_(initial_lambda * (args.castle_peak / args.train_peak))
            if method == "anscombe":
                array = denoise_anscombe(noisy[0].permute(1,2,0).numpy(), args.castle_peak,
                                         model, unbiased=True, sigma_ref=args.sigma_ref)
                restored = torch.from_numpy(np.ascontiguousarray(array.transpose(2,0,1)[None]))
            else:
                z = noisy.to(args.device)
                restored = model(z, z, peak=args.castle_peak)[-1].cpu()
                del z
            if not torch.isfinite(restored).all():
                raise RuntimeError(f"Reconstruccion no finita: {label}")
            record["castle"] = dict(psnr=psnr(restored, clean), ssim=tensor_ssim(restored, clean),
                                     crop_psnr=psnr(restored[region], clean[region]),
                                     crop_ssim=tensor_ssim(restored[region], clean[region]))
            panels.append((label, restored, record["castle"]["crop_psnr"]))
        records.append(record)
        del model, checkpoint
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = ("o-", "s--", "^:", "D-.")
    for ax, metric in zip(axes, ("psnr", "ssim")):
        if args.image_dir is not None:
            baseline = [r for r in rows if r["model"] == records[0]["label"]]
            ax.plot([r["peak"] for r in baseline], [r[f"{metric}_noisy"] for r in baseline],
                    "x--", color="gray", linewidth=0.75, markersize=3.5, label="Entrada ruidosa")
        for index, record in enumerate(records):
            points = [r for r in rows if r["model"] == record["label"]]
            ax.plot([r["peak"] for r in points], [r[metric] for r in points],
                    styles[index % len(styles)], linewidth=0.9, markersize=4,
                    markerfacecolor="none", markeredgewidth=0.8, label=record["label"])
        ax.set(xlabel="Peak Poisson", ylabel="PSNR (dB)" if metric == "psnr" else "SSIM", xscale="log")
        ax.set_xticks(sorted(set(args.peaks)), labels=[f"{p:g}" for p in sorted(set(args.peaks))])
        if not args.variable and args.methods is None:
            ax.axvline(args.train_peak, color="gray", linestyle=":", linewidth=0.75)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{dataset_name}: comparacion de modelos sobre ruido Poisson" if args.methods else
                 f"{dataset_name}: P-P {'variable' if args.variable else 'fijo'}, distintos presupuestos de entrenamiento")
    fig.tight_layout()
    fig.savefig(args.output / "comparison_peaks.png", dpi=200)
    plt.close(fig)
    protocol = dict(models=records, train_peak=args.train_peak, peaks=sorted(set(args.peaks)), seed=args.seed,
                    dataset=dataset_name, image_dir=str(args.image_dir.resolve()) if args.image_dir is not None else None,
                    num_images=len(dataset), noise_source="synthetic",
                    lambda_scaling="per_model" if args.methods else "internal: lambda_checkpoint * peak/peak_reference" if args.variable else "lambda_checkpoint * peak/train_peak",
                    sigma_ref=args.sigma_ref, clip_metrics="per_model" if args.methods else False)
    if args.castle_image is not None:
        export_crops(crop_dir, panels, region)
        protocol.update(castle_image=str(args.castle_image.resolve()), castle_peak=args.castle_peak, crop=args.crop,
                        png="clip [0,1], RGB8 for display; crop PSNR from unquantized reconstruction")
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(f"Resultados: {args.output.resolve()}")


def export_crops(crop_dir, panels, region):
    num_models = len(panels) - 2
    fig = plt.figure(figsize=(max(9, 3 * num_models), 6.5))
    grid = fig.add_gridspec(2, 1)
    top_grid, bottom_grid = grid[0].subgridspec(1, 2), grid[1].subgridspec(1, num_models)
    axes = [fig.add_subplot(top_grid[0, i]) for i in range(2)]
    axes += [fig.add_subplot(bottom_grid[0, i]) for i in range(num_models)]
    for index, (ax, (label, tensor, score)) in enumerate(zip(axes, panels)):
        image = np.rint(np.clip(tensor[region][0].permute(1, 2, 0).numpy(), 0, 1) * 255).astype(np.uint8)
        Image.fromarray(image).save(crop_dir / f"{'clean' if index == 0 else 'noisy' if index == 1 else 'model_' + str(index - 1)}_crop.png")
        ax.imshow(image)
        ax.set_title(label, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        if score is not None:
            ax.set_xlabel(f"{score:.2f} dB".replace(".", ","))
    fig.tight_layout()
    fig.savefig(crop_dir / "comparison_crop.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    # Filas independientes para el README; nunca mas de cuatro columnas.
    groups = [(panels[:2], "reference_crop.png")]
    for start in range(2, len(panels), 4):
        groups.append((panels[start:start+4], "models_crop.png" if start == 2 else f"models_{start//4+1}_crop.png"))
    for group, filename in groups:
        fig, axes = plt.subplots(1, len(group), figsize=(3*len(group), 3.3), squeeze=False)
        for ax, (label, tensor, score) in zip(axes[0], group):
            ax.imshow(np.clip(tensor[region][0].permute(1,2,0).numpy(), 0, 1))
            ax.set_title(label, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if score is not None:
                ax.set_xlabel(f"{score:.2f} dB".replace(".", ","))
        fig.tight_layout(pad=.5, w_pad=.5)
        fig.savefig(crop_dir/filename, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
