"""Compara P-P, P-L2 y TDV oficial con Anscombe sobre una sola observación.

Uso: python scripts/astro/denoise_astro_image.py campo.fits --peak 50 --output campo.npz
Dependencias de lectura: astropy para FITS, imageio para PNG/JPG/TIFF y
tifffile para conservar la profundidad de bits de TIFF.
"""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import checkpoint as model_path, official_model

import argparse
import math

import numpy as np
import torch
from skimage import img_as_float

from evaluate import load_vnet
from ddr.poisson_methods import denoise_anscombe


DEFAULT_PP = model_path("pp_uniform_p5_100_s0_100k_resumable")
DEFAULT_PL2 = model_path("pl2_uniform_p5_100_s0_100k")
DEFAULT_OFFICIAL = official_model("tdv3-3-25-f32-color.pth")
FITS_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fit.gz", ".fts.gz")
RASTER_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def read_observation(path, image_format, normalization, fits_hdu, fits_plane, *, fits_rgb=False):
    path = Path(path)
    if image_format == "auto":
        name = path.name.lower()
        if name.endswith(FITS_SUFFIXES):
            image_format = "fits"
        elif name.endswith(RASTER_SUFFIXES):
            image_format = "raster"
        else:
            raise ValueError(f"Formato desconocido: {path.name}. Indica --format.")

    if image_format == "fits":
        from astropy.io import fits

        if isinstance(fits_hdu, str) and fits_hdu.isdecimal():
            fits_hdu = int(fits_hdu)
        pixels = fits.getdata(path) if fits_hdu is None else fits.getdata(path, fits_hdu)
        if fits_plane is not None:
            if pixels.ndim != 3 or not 0 <= fits_plane < pixels.shape[0]:
                raise ValueError("--fits-plane requiere varios planos FITS y un índice válido")
            pixels = pixels[fits_plane]
        if fits_rgb:
            if fits_plane is not None or pixels.ndim != 3 or pixels.shape[0] != 3:
                raise ValueError("FITS RGB requiere un cubo de forma (3, alto, ancho), sin --fits-plane")
            pixels = np.moveaxis(pixels, 0, -1)
        elif pixels.ndim != 2:
            raise ValueError(f"Se espera un FITS 2D, se obtuvo {pixels.shape}. Para un cubo usa --fits-plane.")
    elif image_format == "raster":
        import imageio.v3 as iio

        if fits_plane is not None or fits_hdu is not None or fits_rgb:
            raise ValueError("--fits-hdu, --fits-plane y --fits-rgb son opciones exclusivas de FITS")
        plugin = "tifffile" if path.suffix.lower() in (".tif", ".tiff") else None
        pixels = iio.imread(path, plugin=plugin)
        if pixels.ndim == 3 and pixels.shape[-1] in (1, 3, 4):
            pixels = pixels[..., 0] if pixels.shape[-1] == 1 else pixels[..., :3]
        elif pixels.ndim != 2:
            raise ValueError(f"Se espera una imagen monocanal, RGB o RGBA, se obtuvo {pixels.shape}")
    else:
        raise ValueError(f"Formato desconocido: {image_format}")

    if normalization == "auto":
        normalization = "minmax" if image_format == "fits" else "dtype"
    if normalization == "minmax":
        values = pixels.astype(np.float64)
    elif normalization == "dtype":
        values = img_as_float(pixels)
    else:
        raise ValueError(f"Normalización desconocida: {normalization}")

    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("La imagen no tiene píxeles finitos")
    lo = float(values[valid].min())
    hi = float(values[valid].max())
    offset, scale = 0.0, 1.0
    if normalization == "minmax":
        offset, scale = lo, hi - lo
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Min–max requiere un rango finito y mayor que cero")
    elif lo < 0 or hi > 1:
        raise ValueError("La conversión por dtype dejó valores fuera de [0, 1]. Usa --normalization minmax.")

    z = np.full(values.shape, np.nan, dtype=np.float32)
    z[valid] = (values[valid] - offset) / scale
    return z, offset, scale


@torch.no_grad()
def reconstruct_loaded_model(z, peak, name, model, config, device, sigma_ref):
    invalid = ~np.isfinite(z)
    # shortcut: relleno temporal con la mediana; usar inferencia con máscara si el área inválida es extensa.
    observation = np.where(invalid, np.nanmedian(z), z) if invalid.any() else z
    gray = z.ndim == 2
    if gray:
        observation = observation[..., None]

    channels = config["R"]["config"]["in_channels"]
    if channels == observation.shape[-1]:
        inputs = observation
    elif gray and channels == 3:
        inputs = np.repeat(observation, 3, axis=-1)
    else:
        raise ValueError(f"{name} espera {channels} canales, imagen de {observation.shape[-1]}")

    if name == "x_anscombe":
        restored = denoise_anscombe(inputs, peak, model, unbiased=True, sigma_ref=sigma_ref)
    else:
        tensor = torch.from_numpy(np.ascontiguousarray(inputs.transpose(2, 0, 1)[None])).to(device)
        restored = model(tensor, tensor, peak=peak if name == "x_pp" else None)[-1][0]
        restored = restored.cpu().numpy().transpose(1, 2, 0)
    restored = restored.mean(axis=-1) if gray else restored
    if restored.shape != z.shape or not np.isfinite(restored).all():
        raise RuntimeError(f"Reconstrucción inválida para {name}, peak {peak:g}")
    return np.where(invalid, np.nan, restored).astype(np.float32, copy=False)


def sweep_reconstructions(z, peaks, checkpoints, device, sigma_ref=25.0, *, noisy_by_peak=None):
    """Entrega (modelo, peak, x) con una observación fija o una por peak."""
    if not peaks or not all(math.isfinite(p) and p > 0 for p in (*peaks, sigma_ref)):
        raise ValueError("Los peaks y sigma_ref deben ser positivos y finitos")
    for checkpoint in checkpoints.values():
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"No se encuentra el checkpoint: {checkpoint}")
    for name, checkpoint in checkpoints.items():
        model, config = load_vnet(checkpoint, device)
        if config["D"]["type"] != ("poisson" if name == "x_pp" else "denoise"):
            raise ValueError(f"Fidelidad incompatible con {name}: {checkpoint}")
        if name == "x_pp" and model.peak_scaling != "relative":
            raise ValueError(f"P-P requiere un checkpoint con escalado interno por peak: {checkpoint}")
        if noisy_by_peak is None and name == "x_pl2":
            result = reconstruct_loaded_model(z, peaks[0], name, model, config, device, sigma_ref)
            for peak in peaks:
                yield name, peak, result
        else:
            for peak in peaks:
                observation = z if noisy_by_peak is None else noisy_by_peak[peak]
                yield name, peak, reconstruct_loaded_model(observation, peak, name, model, config, device, sigma_ref)
        del model


@torch.no_grad()
def reconstruct_astro_image(
    path, *, peak, pp=DEFAULT_PP, pl2=DEFAULT_PL2, official=DEFAULT_OFFICIAL,
    image_format="auto", normalization="auto", fits_hdu=None, fits_plane=None,
    sigma_ref=25.0, device=None,
):
    """Devuelve z, x_pp, x_pl2 y x_anscombe (HW o HWC), más offset y scale.

    Para invertir min–max: imagen * scale + offset.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    z, offset, scale = read_observation(path, image_format, normalization, fits_hdu, fits_plane)
    checkpoints = {"x_pp": pp, "x_pl2": pl2, "x_anscombe": official}
    arrays = dict(z=z, offset=offset, scale=scale)
    for name, _, result in sweep_reconstructions(z, (peak,), checkpoints, device, sigma_ref):
        arrays[name] = result
    return arrays


def export_panels(arrays, output, residual_limit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = {
        "x_pp": "P-P uniforme 100k",
        "x_pl2": "P-L2 uniforme 100k",
        "x_anscombe": "TDV oficial 100k + Anscombe",
    }
    z = arrays["z"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.7), layout="constrained")
    for ax, (key, label) in zip(axes, {"z": "Observación z", **models}.items()):
        ax.imshow(np.clip(arrays[key], 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.savefig(output.with_name(f"{output.stem}_comparison.png"), dpi=180, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
    for ax, (key, label) in zip(axes, models.items()):
        residual = z - arrays[key]
        arrays[f"z_minus_{key}"] = residual
        gray = residual.mean(axis=-1) if residual.ndim == 3 else residual
        ax.imshow(gray, cmap="gray", vmin=-residual_limit, vmax=residual_limit, interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"z − x · escala común ±{residual_limit:g}")
    fig.savefig(output.with_name(f"{output.stem}_residuals.png"), dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="FITS, PNG, JPG o TIFF")
    parser.add_argument("--format", dest="image_format", choices=("auto", "fits", "raster"), default="auto")
    parser.add_argument("--normalization", choices=("auto", "minmax", "dtype"), default="auto",
                        help="auto: min–max en FITS, conversión por dtype en PNG/JPG/TIFF")
    parser.add_argument("--fits-hdu", help="Índice o nombre; por defecto el HDU primario o la primera extensión")
    parser.add_argument("--fits-plane", type=int, help="Índice desde cero en el primer eje de un cubo FITS")
    parser.add_argument("--pp", type=Path, default=DEFAULT_PP)
    parser.add_argument("--pl2", type=Path, default=DEFAULT_PL2)
    parser.add_argument("--official", type=Path, default=DEFAULT_OFFICIAL)
    parser.add_argument("--peak", type=float, required=True, help="Peak supuesto para P-P y Anscombe")
    parser.add_argument("--sigma-ref", type=float, default=25.0)
    parser.add_argument("--device", help="Por defecto CUDA si está disponible, si no CPU")
    parser.add_argument("--output", type=Path, required=True, help="Archivo .npz con z y las tres reconstrucciones")
    parser.add_argument("--panels", action="store_true", help="Exporta paneles PNG y agrega los residuos al NPZ")
    parser.add_argument("--residual-limit", type=float, default=0.1,
                        help="Límite simétrico de visualización para z − x")
    args = vars(parser.parse_args())
    image = args.pop("image")
    output = args.pop("output")
    panels = args.pop("panels")
    residual_limit = args.pop("residual_limit")
    if output.suffix.lower() != ".npz":
        parser.error("--output debe terminar en .npz")
    if panels and (not math.isfinite(residual_limit) or residual_limit <= 0):
        parser.error("--residual-limit debe ser positivo y finito")
    try:
        arrays = reconstruct_astro_image(image, **args)
    except (ImportError, IndexError, OSError, ValueError) as error:
        parser.error(str(error))
    output.parent.mkdir(parents=True, exist_ok=True)
    if panels:
        export_panels(arrays, output, residual_limit)
        arrays["residual_limit"] = residual_limit
    with output.open("wb") as stream:
        np.savez_compressed(stream, **arrays, peak=args["peak"])
    print(f"Reconstrucciones {arrays['z'].shape}: {output.resolve()}")


if __name__ == "__main__":
    main()
