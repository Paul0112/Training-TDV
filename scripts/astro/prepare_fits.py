"""Extrae recortes FITS de B33, LMC, M20 y Malin1 con sus orientaciones registradas."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS

import argparse
import json

from astropy.io import fits
import numpy as np

from scripts.astro.denoise_astro_image import read_observation
from scripts.astro.sweep_astro_real import display_limits, display_stretch, save_unit_png


B33 = "B33/l_3255_750s_debayer_noisy.fit"
# Coordenadas registradas contra las observaciones de la versión original.
# Cada entrada contiene (stem, (x, y, ancho, alto), invertir el eje de filas).
SOURCES = {
    B33: (
        ("l_3255_750s_arm_crop", (1701, 1374, 521, 521), False),
        ("l_3255_750s_beam_crop", (2810, 1271, 1040, 1040), False),
        ("l_3255_750s_stars_crop", (1580, 5, 656, 656), False),
    ),
    "LMC/l_2730_750s_debayer_noisy.fit": (
        ("l_2730_750s_stars_crop", (4386, 2653, 808, 808), False),
        ("l_2730_750s_neb", (887, 484, 838, 838), False),
    ),
    "M20/green.fit": (("m20_greennoise_G", (18, 1471, 538, 530), True),),
    "Malin1/integration2g_clean.fits": (("Malin1_crop", (39, 709, 830, 830), True),),
}
STRETCH = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "fits")
    parser.add_argument("--output", type=Path, default=RESULTS / "astro/test_lineal")
    parser.add_argument("--field", choices=["B33", "LMC", "M20", "Malin1"], nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source, regions in SOURCES.items():
        field = source.split("/")[0]
        if args.field and field not in args.field:
            continue
        records = []
        with fits.open(args.data / source) as hdus:
            header = hdus[0].header.copy()
            pixels = hdus[0].data
        if source == B33 and (pixels.shape != (3, 3464, 5202) or header.get("ROWORDER") != "TOP-DOWN"):
            raise ValueError("B33 no coincide con el tamaño y la orientación registrados")
        rgb = pixels.ndim == 3 and pixels.shape[0] == 3
        if not rgb and pixels.ndim != 2:
            raise ValueError(f"{source}: se esperaba FITS 2D o RGB, se obtuvo {pixels.shape}")
        if source != B33 and ("CTYPE1" in header or "CTYPE2" in header):
            raise ValueError(f"{source}: el recorte requiere actualizar el WCS de la cabecera")
        for stem, (x, y, width, height), flip in regions:
            crop = pixels[..., y:y + height, x:x + width]
            if crop.shape[-2:] != (height, width):
                raise ValueError(f"{stem}: recorte fuera del FITS {source}")
            if flip:
                crop = crop[..., ::-1, :]
            crop_header = header.copy()
            if source == B33:
                for axis, delta in [(1, x), (2, y)]:
                    key = f"CRPIX{axis}"
                    if key in crop_header:
                        crop_header[key] -= delta
            crop_header.add_history(f"Cutout {source}: x={x}, y={y}, w={width}, h={height}; zero-based.")
            crop_header.add_history(f"Rows reversed to match presentation orientation: {flip}.")
            path = args.output / f"{stem}.fits"
            fits.PrimaryHDU(np.ascontiguousarray(crop), header=crop_header).writeto(
                path, overwrite=True, checksum=True,
            )
            if not np.array_equal(fits.getdata(path), crop, equal_nan=True):
                raise RuntimeError(f"{path}: los valores del recorte cambiaron al guardar")
            z, offset, scale = read_observation(path, "fits", "minmax", None, None, fits_rgb=rgb)
            preview = args.output / stem / "z.png"
            preview.parent.mkdir(exist_ok=True)
            limits = display_limits(z)
            save_unit_png(preview, display_stretch(z, limits, STRETCH))
            records.append(dict(file=path.name, source=source, xywh=[x, y, width, height],
                                reverse_rows=flip, offset=offset, scale=scale,
                                display=dict(stretch="asinh", a=STRETCH, limits=limits)))
            print(f"{path.name}: {width} x {height} px; {source}", flush=True)
        manifest = dict(coordinates="zero-based x,y,width,height in source FITS array", crops=records)
        (args.output / f"{field.lower()}_recortes.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
