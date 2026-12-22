"""Repite la fotometría de M81 y M82 con Poisson sintético sobre FITS lineales."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS

import argparse
import json
import shutil
from types import SimpleNamespace

from astropy.io import fits
import numpy as np
import torch

from scripts.photometry.astro_relative_photometry import measure
from scripts.astro.denoise_astro_image import read_observation, sweep_reconstructions
from ddr.data import add_poisson_noise
from scripts.photometry.plot_flujo import plot_ratios
from scripts.photometry.revisar_fotometria import plot_comparison
from scripts.astro.sweep_astro_real import (
    DEFAULT_OFFICIAL_GRAY, DEFAULT_PL2_GRAY, DEFAULT_PP_GRAY,
    display_limits, display_stretch, save_unit_png,
)


SOURCE = DATA / "fits/M812/Harry m82andm81_clean.fit"
SELECTIONS = RESULTS / "astro/fotometria_filtrada"
DEFAULT_OUTPUT = RESULTS / "astro/fotometria_lineal"
# x, y, ancho, alto en el FITS. Se invierten las filas como en el PNG de control.
CROPS = {"m81": (642, 734, 699, 699), "m82": (2264, 918, 694, 694)}
STRETCH = 0.05


def prepare(source, selections, output, fields):
    with fits.open(source) as hdus:
        data = hdus[0].data
        header = hdus[0].header.copy()
    if data.shape != (2205, 3687) or "CTYPE1" in header or "CTYPE2" in header:
        raise ValueError(f"El FITS no coincide con el campo registrado: {source}")
    for field in fields:
        x, y, width, height = CROPS[field]
        crop = np.ascontiguousarray(data[y:y + height, x:x + width][::-1])
        info = json.loads((selections / field / "seleccion.json").read_bytes())
        if info["shape"] != [height, width] or info["roi"] is not None:
            raise ValueError(f"La selección de {field} no corresponde al recorte registrado")
        folder = output / field
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("estrellas.csv", "seleccion.json"):
            if not (folder / name).exists():
                shutil.copyfile(selections / field / name, folder / name)
        target = folder / "y.fits"
        cutout_header = header.copy()
        cutout_header.pop("ROWORDER", None)
        cutout_header.add_history(f"Cutout {source.name}: xywh={x},{y},{width},{height}, zero-based.")
        cutout_header.add_history("Rows reversed to match the legacy PNG and aperture coordinates.")
        fits.PrimaryHDU(crop, header=cutout_header).writeto(target, overwrite=True, checksum=True)
        if not np.array_equal(fits.getdata(target), crop, equal_nan=True):
            raise RuntimeError(f"El FITS de salida cambió los valores de {field}")
        print(f"Preparado {target}: {width} × {height} px", flush=True)


def run(field, folder, args):
    y, offset, scale = read_observation(folder / "y.fits", "fits", "minmax", None, None)
    if not np.isfinite(y).all():
        raise ValueError(f"{field}: Poisson sintético requiere un recorte finito")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    z = add_poisson_noise(torch.from_numpy(y)[None, None], peak=args.peak, generator=generator)[0, 0].numpy()
    checkpoints = dict(x_pp=args.pp_gray, x_pl2=args.pl2_gray, x_anscombe=args.official_gray)
    images = {"y": y, "z": z}
    for name, _, output in sweep_reconstructions(z, (args.peak,), checkpoints, args.device):
        images[name] = output
        print(f"{field}: reconstrucción {name}", flush=True)

    measure(SimpleNamespace(field=field, peak=args.peak), folder, plot_combined=False, images=images,
            input_description="Recorte FITS integrado en min–max, Poisson sintético y reconstrucciones lineales")
    result = folder / f"peak_{args.peak:g}"
    limits = display_limits(z)
    for name, image in images.items():
        np.save(result / f"{name}_linear.npy", image)
        save_unit_png(result / f"{name}.png", display_stretch(image, limits, STRETCH))
    protocol = dict(peak=args.peak, seed=args.seed, source="y.fits", offset=offset, scale=scale,
                    noise="Poisson(peak * y) / peak", display=dict(asinh=STRETCH, limits=limits),
                    checkpoints={name: str(path) for name, path in checkpoints.items()})
    (result / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    csv_path = result / "flujo_por_estrella.csv"
    medians = {}
    for reference in ("y", "z"):
        n, ratios = plot_comparison(csv_path, reference, title=f"{field.upper()} · peak {args.peak:g}")
        plot_ratios(csv_path, reference, f"{field.upper()} lineal · peak {args.peak:g}")
        medians[reference] = dict(stars=n, pp=ratios[0], pl2=ratios[1], anscombe=ratios[2])
        print(f"{field.upper()} F(x)/F({reference}), n={n}: {np.round(ratios, 3)}")
    (result / "medianas.json").write_text(json.dumps(medians, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Genera los FITS y copia las selecciones")
    parser.add_argument("--field", choices=CROPS, nargs="+", default=tuple(CROPS))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--selections", type=Path, default=SELECTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--peak", type=float, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pp-gray", type=Path, default=DEFAULT_PP_GRAY)
    parser.add_argument("--pl2-gray", type=Path, default=DEFAULT_PL2_GRAY)
    parser.add_argument("--official-gray", type=Path, default=DEFAULT_OFFICIAL_GRAY)
    args = parser.parse_args()
    if not np.isfinite(args.peak) or args.peak <= 0:
        parser.error("--peak debe ser positivo y finito")
    if args.prepare_only:
        prepare(args.source, args.selections, args.output, args.field)
    else:
        for field in args.field:
            run(field, args.output / field, args)


if __name__ == "__main__":
    main()
