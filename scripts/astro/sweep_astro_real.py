"""Exporta observaciones, reconstrucciones y residuos PNG por peak."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import OUTPUT as RESULTS, checkpoint as model_path, official_model

import argparse
import json
import math

import numpy as np
from PIL import Image
import torch
from skimage.metrics import structural_similarity

from scripts.astro.denoise_astro_image import (
    DEFAULT_OFFICIAL, DEFAULT_PL2, DEFAULT_PP, read_observation, sweep_reconstructions,
)
from ddr.data import add_poisson_noise, psnr


PEAKS = (5, 10, 20, 30, 50, 100, 500, 1000)
DEFAULT_PP_GRAY = model_path("pp_gray_uniform_p5_100_s0_100k")
DEFAULT_PL2_GRAY = model_path("pl2_gray_uniform_p5_100_s0_100k")
DEFAULT_OFFICIAL_GRAY = official_model("tdv3-3-25-f32-gray.pth")


def save_unit_png(path, image):
    pixels = np.rint(np.clip(np.nan_to_num(image), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(pixels).save(path)


def save_residual_png(path, reference, reconstruction, limit):
    residual = reference - reconstruction
    if residual.ndim == 3:
        residual = residual.mean(axis=-1)
    save_unit_png(path, 0.5 + residual / (2 * limit))


def display_limits(observation):
    low, high = np.nanpercentile(observation, (1, 99.9))
    if high <= low:
        low, high = np.nanmin(observation), np.nanmax(observation)
    if high <= low:
        high = low + 1
    return float(low), float(high)


def display_stretch(image, limits, strength):
    low, high = limits
    scaled = np.clip((image - low) / (high - low), 0, 1)
    return np.arcsinh(scaled / strength) / np.arcsinh(1 / strength)


def score(y, image):
    value = psnr(image, y, data_range=1.0)
    return {
        "psnr": value if math.isfinite(value) else "inf",
        "ssim": float(structural_similarity(y, image, data_range=1.0,
                                            channel_axis=-1 if y.ndim == 3 else None)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--output", type=Path,
                        help="Por defecto TDV_OUTPUT/astro, con clean_poisson para ruido sintético")
    parser.add_argument("--synthetic-poisson", action="store_true",
                        help="Usa cada imagen como y y genera una observación Poisson por peak")
    parser.add_argument("--fits-rgb", action="store_true", help="Lee FITS RGB en orden (3, alto, ancho)")
    parser.add_argument("--display-asinh", type=float,
                        help="Parámetro a del stretch asinh. Solo afecta los PNG de z y x y guarda los arrays lineales")
    parser.add_argument("--seed", type=int, default=1234, help="Semilla para el ruido sintético")
    parser.add_argument("--peaks", type=float, nargs="+", default=PEAKS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--residual-limit", type=float, default=0.1,
                        help="Escala simétrica compartida de los residuos PNG")
    parser.add_argument("--pp", type=Path, default=DEFAULT_PP)
    parser.add_argument("--pl2", type=Path, default=DEFAULT_PL2)
    parser.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--pp-gray", type=Path, default=DEFAULT_PP_GRAY)
    parser.add_argument("--pl2-gray", type=Path, default=DEFAULT_PL2_GRAY)
    parser.add_argument("--official-gray", type=Path, default=DEFAULT_OFFICIAL_GRAY)
    args = parser.parse_args()
    mode = args.synthetic_poisson
    output_root = args.output or RESULTS / ("astro/clean_poisson" if mode else "astro")
    peaks = sorted(set(args.peaks))
    if not all(math.isfinite(p) and p > 0 for p in (*peaks, args.residual_limit)):
        parser.error("Los peaks y --residual-limit deben ser positivos y finitos.")
    if args.display_asinh is not None:
        if mode or not math.isfinite(args.display_asinh) or not 0 < args.display_asinh <= 1:
            parser.error("--display-asinh requiere un valor en (0, 1] y una observación real.")
    if len({path.stem for path in args.images}) != len(args.images):
        parser.error("Las imágenes deben tener nombres distintos sin extensión.")

    for path in args.images:
        if not path.is_file():
            parser.error(f"No se encuentra la imagen: {path}")

    for path in args.images:
        image, offset, scale = read_observation(path, "auto", "auto", None, None, fits_rgb=args.fits_rgb)
        if image.ndim == 3 and np.array_equal(image[..., 0], image[..., 1], equal_nan=True) and np.array_equal(image[..., 0], image[..., 2], equal_nan=True):
            image = image[..., 0]
        gray = image.ndim == 2
        checkpoints = (
            dict(x_pp=args.pp_gray, x_pl2=args.pl2_gray, x_anscombe=args.official_gray) if gray
            else dict(x_pp=args.pp, x_pl2=args.pl2, x_anscombe=args.official)
        )
        for checkpoint in checkpoints.values():
            if not checkpoint.is_file():
                parser.error(f"No se encuentra el checkpoint para {path.name}: {checkpoint}")

        if mode and not np.isfinite(image).all():
            parser.error(f"La referencia sintética requiere píxeles finitos: {path}")
        folder = output_root / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        observations = None
        metrics = {}
        limits = display_limits(image) if args.display_asinh is not None else None
        if mode:
            save_unit_png(folder / "y.png", image)
            channels_first = image[None] if gray else np.moveaxis(image, -1, 0)
            y_tensor = torch.from_numpy(np.ascontiguousarray(channels_first))[None]
            observations = {}
            for peak in peaks:
                generator = torch.Generator(device="cpu").manual_seed(args.seed)
                noisy = add_poisson_noise(y_tensor, peak=peak, generator=generator)[0].numpy()
                z = noisy[0] if gray else np.moveaxis(noisy, 0, -1)
                observations[peak] = z
                peak_folder = folder / f"peak_{peak:g}"
                peak_folder.mkdir(exist_ok=True)
                save_unit_png(peak_folder / "z.png", z)
                metrics[f"{peak:g}"] = {"z": score(image, z)}
        else:
            view = display_stretch(image, limits, args.display_asinh) if limits is not None else image
            save_unit_png(folder / "z.png", view)
            if limits is not None:
                np.save(folder / "z_linear.npy", image)
        for name, peak, x in sweep_reconstructions(
            image, peaks, checkpoints, args.device, noisy_by_peak=observations,
        ):
            output = folder / f"peak_{peak:g}"
            output.mkdir(exist_ok=True)
            view = display_stretch(x, limits, args.display_asinh) if limits is not None else x
            save_unit_png(output / f"{name}.png", view)
            if limits is not None:
                np.save(output / f"{name}_linear.npy", x)
            z = observations[peak] if mode else image
            save_residual_png(output / f"z_minus_{name}.png", z, x, args.residual_limit)
            if mode:
                save_residual_png(output / f"y_minus_{name}.png", image, x, args.residual_limit)
                metrics[f"{peak:g}"][name] = score(image, x)
            print(f"{path.name}: peak {peak:g}, {name}", flush=True)

        protocol = dict(
            source=str(path.resolve()), input_shape=list(image.shape), added_noise=mode,
            peaks=peaks, peak_use="P-P and Anscombe use peak during inference; P-L2 uses z",
            sigma_ref=25, offset=offset, scale=scale, residual_limit=args.residual_limit,
            residual="signed z-x and (if synthetic) y-x before PNG clipping; RGB mean if color; zero is midgray",
            png="native pixel dimensions; clip to [0,1] and quantize to 8 bits",
            checkpoints={name: str(checkpoint.resolve()) for name, checkpoint in checkpoints.items()},
        )
        if mode:
            protocol.update(
                noise="Poisson(peak * y) / peak; same realization per image and peak for all models",
                seed=args.seed, reference="provided clean PNG used as y",
                metrics_domain="normalized arrays before PNG clipping and quantization; data_range=1",
                metrics_by_peak=metrics,
            )
        if limits is not None:
            protocol["display"] = dict(stretch="asinh", a=args.display_asinh, limits=limits,
                                       estimated_from="observación z, percentiles 1 y 99.9; común a canales y modelos",
                                       applied_to="PNG de z y x", linear_arrays="float32 .npy")
        (folder / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
