"""Exporta PNG individuales de water castle para las comparaciones registradas."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import OUTPUT as RESULTS

import argparse
import json

import numpy as np
import torch
from PIL import Image

from evaluate import load_vnet, tensor_ssim
from ddr.data import add_noise, add_poisson_noise, psnr
from ddr.poisson_methods import denoise_anscombe


def save_montage(directory, report, protocol):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parameter = report["noise"]
    panels = [("clean", "Limpio", None),
              ("noisy", f"Degradado ({parameter} {report['level']})", report["noisy"]["crop_psnr"])]
    for arm, field in (("fixed", "first_label"), ("matched", "second_label")):
        key = next(k for k in report["results"] if k.startswith(arm + "__"))
        result = report["results"][key]
        panels.append((key, protocol.get(field) or Path(result["checkpoint"]).parent.name,
                       result["metrics"]["crop_psnr"]))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
    for ax, (name, label, score) in zip(axes, panels):
        with Image.open(directory / f"{name}_crop.png") as image:
            ax.imshow(image.copy())
        ax.set_title(label, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if score is not None:
            ax.set_xlabel(f"{score:.2f} dB".replace(".", ","))
    fig.tight_layout(pad=.6, w_pad=.5)
    fig.savefig(directory / "comparison_crop.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_pair(tensor, directory, name, crop):
    array = tensor[0].permute(1, 2, 0).numpy()
    image = Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8))
    image.save(directory / f"{name}_full.png")
    top, left, height, width = crop
    image.crop((left, top, left + width, top + height)).save(directory / f"{name}_crop.png")


def scores(tensor, clean, crop):
    top, left, height, width = crop
    section = (slice(None), slice(None), slice(top, top + height), slice(left, left + width))
    return dict(psnr=psnr(tensor, clean), ssim=tensor_ssim(tensor, clean),
                crop_psnr=psnr(tensor[section], clean[section]),
                crop_ssim=tensor_ssim(tensor[section], clean[section]))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, default=RESULTS / "benchmark")
    parser.add_argument("--folders", nargs="+", help="Nombres de carpetas; por defecto comparaciones gaussian_*, gg_*, pp_* y pl2_*")
    parser.add_argument("--crop", type=int, nargs=4, default=[0, 100, 150, 150], metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"))
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--montage", action="store_true", help="Generar tambien crop limpio/ruidoso/modelo1/modelo2 en una fila")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    clean = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)[None]))
    top, left, height, width = args.crop
    if min(top, left) < 0 or min(height, width) < 7 or top + height > array.shape[0] or left + width > array.shape[1]:
        parser.error("Recorte fuera de la imagen o menor que 7x7")
    folders = ([args.measurements / name for name in args.folders] if args.folders else
               sorted(p.parent for p in args.measurements.glob("*/protocol.json")
                      if p.parent.name.startswith(("gaussian_", "gg_", "pp_", "pl2_"))))
    if not folders:
        parser.error("No se encontraron comparaciones con protocol.json")
    cache = {}
    for folder in folders:
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        if "models" in protocol:
            print(f"Omitiendo {folder.name}: compare_pp_fixed.py genera su propio montaje multicheckpoint", flush=True)
            continue
        if not all(k in protocol for k in ("fixed", "matched")):
            raise ValueError(f"Protocolo sin checkpoints: {folder}")
        gaussian_noise = "sigmas" in protocol
        levels = [15, 50] if gaussian_noise else [30, 50]
        for level in levels:
            kind = "sigma" if gaussian_noise else "peak"
            directory = folder / "water_castle" / f"{kind}_{level}"
            directory.mkdir(parents=True, exist_ok=True)
            generator = torch.Generator(device="cpu").manual_seed(args.seed)
            noisy = (add_noise(clean, level, generator, 255.) if gaussian_noise else
                     add_poisson_noise(clean, peak=level, generator=generator))
            save_pair(clean, directory, "clean", args.crop)
            save_pair(noisy, directory, "noisy", args.crop)
            report = dict(image=str(args.image.resolve()), seed=args.seed, crop=args.crop,
                          noise=kind, level=level, png="RGB 8bit, clipped for display only",
                          noisy=scores(noisy, clean, args.crop), results={})
            for arm in ("fixed", "matched"):
                checkpoint = Path(protocol[arm])
                # Los protocolos se generan en la remota: respetar la ruta exacta registrada.
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Checkpoint registrado no encontrado: {checkpoint}")
                mode = protocol.get("anscombe", "none")
                if protocol.get("pp_vs_gg") and arm == "matched":
                    mode = "none"
                uniform = (protocol.get("variable_protocol") == "uniform" and arm == "matched") or (
                    protocol.get("variable_uniform", False) and (protocol.get("pp_vs_gg") or arm == "matched"))
                reference = protocol.get("sigma_ref", 25.)
                train_peak = protocol.get("train_peak", 50.)
                key = (str(checkpoint.resolve()), kind, level, mode, uniform, reference, train_peak)
                if key not in cache:
                    print(f"Reconstruyendo {checkpoint.parent.name}: {kind}={level}, Anscombe={mode}", flush=True)
                    model, config = load_vnet(checkpoint, args.device)
                    blind = uniform or config.get("noise_training", {}).get("noise_type") == "gaussian"
                    if uniform:
                        model.noise_training = {**getattr(model, "noise_training", {}), "noise_type": "gaussian"}
                    z = noisy.to(args.device)
                    if mode == "unbiased":
                        restored_array = denoise_anscombe(noisy[0].permute(1, 2, 0).numpy(),
                                                         level, model, unbiased=True, sigma_ref=reference)
                        restored = torch.from_numpy(np.ascontiguousarray(restored_array.transpose(2, 0, 1)[None]))
                    else:
                        scale = reference / level if gaussian_noise and not blind else 1.
                        if not gaussian_noise and config["D"]["type"] == "poisson":
                            if config["D"].get("config", {}).get("peak_scaling", "none") == "none":
                                model.lmbda.mul_(level / train_peak)
                        restored = (model(z * scale, z * scale, peak=None if gaussian_noise else level)[-1] / scale).cpu()
                    if not torch.isfinite(restored).all():
                        raise RuntimeError(f"Reconstruccion no finita: {checkpoint}")
                    cache[key] = restored, dict(checkpoint=str(checkpoint), anscombe=mode,
                                               blind=blind, metrics=scores(restored, clean, args.crop))
                    del model, z
                restored, info = cache[key]
                name = f"{arm}__{checkpoint.parent.name}"
                save_pair(restored, directory, name, args.crop)
                report["results"][name] = info
            (directory / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if args.montage:
                save_montage(directory, report, protocol)
        print(f"Guardado: {folder / 'water_castle'}", flush=True)


if __name__ == "__main__":
    main()
