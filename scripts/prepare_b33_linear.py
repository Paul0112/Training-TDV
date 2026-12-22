"""Recorta la toma individual B33 en las mismas regiones de los JPG de control."""

import json

from astropy.io import fits
import numpy as np

from denoise_astro_image import ROOT, read_observation
from sweep_astro_real import display_limits, display_stretch, save_unit_png


SOURCE = ROOT / "datasets/fits/B33/l_3255_750s_debayer_noisy.fit"
OUTPUT = ROOT / "datasets/fits/test_lineal"
# Coordenadas de los JPG registradas sobre el FITS, desde arriba y desde cero.
# (x, y, ancho, alto)
CROPS = {"arm": (1701, 1374, 521, 521), "beam": (2810, 1271, 1040, 1040),
         "stars": (1580, 5, 656, 656)}
STRETCH = 0.05


def main():
    with fits.open(SOURCE) as hdus:
        header = hdus[0].header.copy()
        pixels = hdus[0].data
    if pixels.shape != (3, 3464, 5202) or header.get("ROWORDER") != "TOP-DOWN":
        raise ValueError(f"El tamaño o la orientación de {SOURCE} no coincide con el FITS registrado")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (x, y, width, height) in CROPS.items():
        stem = f"l_3255_750s_{name}_crop"
        path = OUTPUT / f"{stem}.fits"
        crop = np.ascontiguousarray(pixels[:, y:y + height, x:x + width])
        crop_header = header.copy()
        crop_header.add_history(f"Pixel crop from {SOURCE.name}: x={x}, y={y}, w={width}, h={height}; zero-based.")
        fits.PrimaryHDU(crop, header=crop_header).writeto(path, overwrite=True, checksum=True)
        if not np.array_equal(fits.getdata(path), crop):
            raise RuntimeError(f"Los píxeles de {path} difieren del FITS de origen")
        observation, offset, scale = read_observation(path, "fits", "minmax", None, None, fits_rgb=True)
        limits = display_limits(observation)
        preview = OUTPUT / stem / "z.png"
        preview.parent.mkdir(exist_ok=True)
        save_unit_png(preview, display_stretch(observation, limits, STRETCH))
        records.append(dict(file=path.name, xywh=[x, y, width, height], offset=offset, scale=scale,
                            display=dict(stretch="asinh", a=STRETCH, limits=limits)))
        print(f"{path.name}: x={x}, y={y}, {width} x {height} px")
    (OUTPUT / "b33_recortes.json").write_text(
        json.dumps(dict(source=SOURCE.name, coordinates="zero-based x,y,width,height", crops=records), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
