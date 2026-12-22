"""Recorta observaciones, reconstrucciones y residuos del barrido ya guardado."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import OUTPUT as RESULTS

import argparse
import json
from math import sqrt

from PIL import Image


# Cada zoom indica fracción del área y centro (x, y) desde la esquina superior izquierda.
ZOOMS = {
    "l_2730_750s_stars_crop": [("campo_denso", 1/6, 0.48, 0.48)],
    "m20_greennoise_G": [("estrella_beam", 1/6, 0.087, 0.598),
                        ("brazo_inferior", 1/6, 0.47, 0.878)],
    "l_3255_750s_arm_crop": [("borde_nebular", 1/4, 0.635, 0.638)],
    "l_3255_750s_beam_crop": [("estrella_beam", 1/4, 0.31, 0.782),
                              ("nebulosidad_superior_derecha", 1/4, 0.65, 0.25)],
    "l_2730_750s_neb": [("centro", 1/6, 0.49, 0.50),
                       ("esquina_superior_izquierda", 1/6, 0.12, 0.13)],
    "Malin1_crop": [("nucleo", 1/6, 0.493, 0.492)],
}
SYNTHETIC_ZOOMS = {
    "M42_clean_crop": [("brazos_inferiores_izquierda", 1/6, 0.245, 0.70),
                      ("brazos_oscuros_derecha", 1/6, 0.785, 0.68)],
    "M42_clean_crop_02": [("centro_estelar", 1/6, 0.50, 0.50)],
    "M51_clean": [("encuentro_de_galaxias", 1/6, 0.35, 0.42)],
    "Harry_m81_clean": [("brazos_del_disco", 1/6, 0.70, 0.63)],
}
MODELS = ("pp", "pl2", "anscombe")


def export_zooms(sweep_root, output_root, zoom_specs=ZOOMS):
    for stem, zooms in zoom_specs.items():
        source = sweep_root / stem
        protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        synthetic = protocol["added_noise"]
        primary = Path("y.png" if synthetic else "z.png")
        with Image.open(source / primary) as full:
            width, height = full.size
        images = [primary, *(
            Path(f"peak_{peak:g}") / f"{prefix}x_{model}.png"
            for peak in protocol["peaks"]
            for prefix in (("", "z_minus_", "y_minus_") if synthetic else ("", "z_minus_"))
            for model in MODELS
        )]
        if synthetic:
            images.extend(Path(f"peak_{peak:g}") / "z.png" for peak in protocol["peaks"])
        windows = {}
        for zoom, area_fraction, x, y in zooms:
            side_fraction = sqrt(area_fraction)
            w, h = round(width * side_fraction), round(height * side_fraction)
            left = min(max(round(width * x - w / 2), 0), width - w)
            top = min(max(round(height * y - h / 2), 0), height - h)
            windows[zoom] = (left, top, left + w, top + h)
        for image in images:
            with Image.open(source / image) as full:
                if full.size != (width, height):
                    raise ValueError(f"Dimensiones distintas de {primary}: {source / image}")
                for zoom, box in windows.items():
                    output = output_root / stem / zoom / image
                    output.parent.mkdir(parents=True, exist_ok=True)
                    full.crop(box).save(output)
        for zoom, area_fraction, x, y in zooms:
            box = windows[zoom]
            metadata = dict(
                source=str(source.resolve()), original_size=[width, height],
                area_fraction=area_fraction, requested_center=[x, y], crop_box=list(box),
                convention="left, top, right, bottom; right and bottom exclusive",
                peaks=protocol["peaks"], residual_limit=protocol["residual_limit"],
            )
            (output_root / stem / zoom / "crop.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
            )
            print(f"{stem}/{zoom}: {box[2] - box[0]} x {box[3] - box[1]} px · {len(images)} PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="Recortes de la sección Poisson sintética")
    parser.add_argument("--sweep-root", type=Path)
    parser.add_argument("--output", type=Path, default=RESULTS / "astro/zooms")
    parser.add_argument("--stems", nargs="+", help="Exporta solo estos nombres de recorte")
    args = parser.parse_args()
    root = args.sweep_root or RESULTS / ("astro/clean_poisson" if args.synthetic else "astro")
    specs = SYNTHETIC_ZOOMS if args.synthetic else ZOOMS
    if args.stems and not args.synthetic:
        specs = {**specs, "l_3255_750s_stars_crop": [("campo_estelar", 1/4, 0.50, 0.55)]}
    names = args.stems or specs
    if missing := set(names) - specs.keys():
        parser.error(f"No hay zooms definidos para: {', '.join(sorted(missing))}")
    export_zooms(root, args.output, {name: specs[name] for name in names})
