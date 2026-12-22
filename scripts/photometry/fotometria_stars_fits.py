"""Compara modelos TDV en los archivos stars*.fits mediante fotometría por aperturas."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS

import argparse
import csv
import json
import math
from shutil import copyfile
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from astropy.io import fits

from scripts.photometry.astro_relative_photometry import MODELS, detect_stars, measure, plot_stars
from scripts.astro.denoise_astro_image import reconstruct_loaded_model, sweep_reconstructions
from ddr.data import add_poisson_noise
from evaluate import load_vnet
from scripts.photometry.revisar_fotometria import plot_comparison
from scripts.astro.sweep_astro_real import DEFAULT_OFFICIAL_GRAY, DEFAULT_PL2_GRAY, DEFAULT_PP_GRAY


PEAKS = (10, 50, 1000)
DEFAULT_OUTPUT = RESULTS / "astro/fotometria_stars_fits"
PROFILE_LABELS = {"gaussian": "Gaussiano", "moffat": "Moffat", "airy": "Airy"}
PARAMETERS = {
    "easy": (4.7, 30, (8, 10, 12)),
    "medium": (4, 50, (6, 7.8, 8.5)),
    "hard": (4, 10, (6, 7, 8)),
    "bg": (2.5, 3, (6, 8, 10)),
}


def read_fits(path):
    data = np.asarray(fits.getdata(path), dtype=np.float64)
    if data.ndim != 2 or not np.all(np.isfinite(data) & (data >= 0)) or data.max() <= 0:
        raise ValueError(f"Se requiere un FITS 2D finito, no negativo y con máximo positivo: {path}")
    return data


def select_stars(path, y, folder):
    category = next((key for key in ("medium", "hard", "bg") if key in path.stem.split("_")), "easy")
    fwhm, threshold, aperture = PARAMETERS[category]
    noisy_input = path.stem.endswith("_noisy")
    clean_path = path.with_name(path.name.replace("_noisy.fits", "_clean.fits"))
    detection_path = clean_path if noisy_input and clean_path.is_file() else path
    detection_image = y if detection_path == path else read_fits(detection_path)
    if detection_image.shape != y.shape:
        raise ValueError(f"El FITS de detección no tiene el mismo tamaño que {path}")
    positions = detect_stars(detection_image, fwhm, threshold)
    r_out = aperture[2]
    complete = ((positions - r_out >= 0) & (positions + r_out <= np.array(y.shape[::-1]) - 1)).all(axis=1)
    if not complete.any():
        raise ValueError(f"Ninguna detección tiene un anillo completo en {path}")
    ids = np.arange(1, len(positions) + 1)
    with (folder / "estrellas.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "x", "y", "usar"))
        writer.writerows((i, x, yy, int(use)) for i, (x, yy), use in zip(ids, positions, complete))
    reference_type = "ya_ruidosa" if noisy_input else "sintetica_limpia" if path.stem.endswith("_clean") else "origen_sin_verificar"
    selection = dict(field=path.stem, roi=None, shape=list(y.shape), aperture=aperture,
                     fwhm=fwhm, threshold=threshold, referencia=path.name,
                     referencia_tipo=reference_type, deteccion=detection_path.name)
    (folder / "seleccion.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    plot_stars(detection_image, positions[complete], ids[complete],
               f"{path.stem} · {complete.sum()} de {len(ids)} detecciones", folder / "seleccion.png", aperture)
    print(f"{path.name}: {complete.sum()}/{len(ids)} detecciones con anillo completo", flush=True)
    return reference_type


def evaluate_field(path, y, folder, reference_type, args):
    scale = float(y.max())
    clean = torch.from_numpy((y / scale).astype(np.float32))
    seeds = {peak: args.seed + i for i, peak in enumerate(PEAKS)}
    observations = {
        peak: add_poisson_noise(clean, peak=peak, generator=torch.Generator().manual_seed(seed)).numpy()
        for peak, seed in seeds.items()
    }
    checkpoints = dict(x_pp=args.pp_gray, x_pl2=args.pl2_gray, x_anscombe=args.official_gray)
    images = {peak: {"y": y, "z": z.astype(float) * scale} for peak, z in observations.items()}
    for model, peak, restored in sweep_reconstructions(clean.numpy(), PEAKS, checkpoints, args.device,
                                                       noisy_by_peak=observations):
        images[peak][model] = restored.astype(float) * scale
    for peak, panels in images.items():
        measure(SimpleNamespace(field=path.stem, peak=peak), folder, images=panels, plot_combined=False,
                input_description="FITS en unidades de entrada; Poisson sintético aplicado al archivo de referencia")
        result = folder / f"peak_{peak}"
        report_path = result / "fotometria.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report.update(seed=seeds[peak], scale=scale,
                      checkpoints={name: str(checkpoint) for name, checkpoint in checkpoints.items()})
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        csv_path = result / "flujo_por_estrella.csv"
        plot_comparison(csv_path, "y")
        n_z, ratios_z = plot_comparison(csv_path, "z")
        for (key, label), ratio_z in zip(MODELS.items(), ratios_z):
            yield (path.name, reference_type, peak, label, report["sources"], n_z,
                   report["ratios"]["z"]["median"], report["ratios"][key]["median"], ratio_z)


def evaluate_profile_direct(args):
    peak = 10
    profile = args.gl2_directo_perfil
    label = PROFILE_LABELS[profile]
    fields = [f"stars_{profile}{suffix}_clean" for suffix in ("", "_medium", "_hard")]
    model, config = load_vnet(args.official_gray, args.device)
    if config["R"]["config"]["in_channels"] != 1 or config["D"]["type"] != "denoise":
        raise ValueError("G-L2 directo requiere un checkpoint gris con fidelidad cuadrática")

    rows = []
    for field in fields:
        previous = args.previous / field
        old_report = json.loads((previous / "peak_10/fotometria.json").read_text(encoding="utf-8"))
        y = read_fits(args.data / f"{field}.fits")
        scale, seed = float(old_report["scale"]), int(old_report["seed"])
        if scale != float(y.max()):
            raise ValueError(f"El FITS de {field} no coincide con la escala del barrido anterior")
        clean = torch.from_numpy((y / scale).astype(np.float32))
        z = add_poisson_noise(clean, peak=peak, generator=torch.Generator().manual_seed(seed)).numpy()
        x = reconstruct_loaded_model(z, peak, "x_gl2", model, config, args.device, sigma_ref=25.0)

        folder = args.output / field
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("estrellas.csv", "seleccion.json"):
            copyfile(previous / name, folder / name)
        images = {"y": y, "z": z.astype(float) * scale, "x_gl2": x.astype(float) * scale}
        measure(SimpleNamespace(field=field, peak=peak), folder, images=images, plot_combined=False,
                input_description="TDV oficial gris aplicado directamente a la observación Poisson")
        report_path = folder / "peak_10/fotometria.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        noisy_ratio = report["ratios"]["z"]["median"]
        if (report["sources"] != old_report["sources"]
                or not math.isclose(noisy_ratio, old_report["ratios"]["z"]["median"], rel_tol=1e-7)):
            raise ValueError(f"No se reprodujo la fotometría de entrada del barrido anterior para {field}")
        report.update(seed=seed, scale=scale, checkpoint=str(args.official_gray))
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        with report_path.with_name("flujo_por_estrella.csv").open(encoding="utf-8", newline="") as stream:
            ratios_z = [float(row["F_x_gl2"]) / float(row["F_z"])
                        for row in csv.DictReader(stream) if float(row["F_z"]) > 0]
        if not ratios_z:
            raise ValueError(f"No hay estrellas con flujo positivo en la observación de {field}")
        rows.append((field, seed, report["sources"], len(ratios_z), noisy_ratio,
                     report["ratios"]["x_gl2"]["median"], float(np.median(ratios_z))))

    averages = tuple(mean(row[column] for row in rows) for column in (4, 5, 6))
    with (args.output / "resumen.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("campo", "seed", "n_Fy", "n_Fz", "mediana_Fz/Fy", "mediana_Fx/Fy", "mediana_Fx/Fz"))
        writer.writerows(rows)
        writer.writerow((f"{label}: promedio de tres medianas", "", "", "", *averages))
    print(f"{label}, peak {peak}: F(z)/F(y) = {averages[0]:.4f}, F(x)/F(y) = {averages[1]:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA / "fits")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--pp-gray", type=Path, default=DEFAULT_PP_GRAY)
    parser.add_argument("--pl2-gray", type=Path, default=DEFAULT_PL2_GRAY)
    parser.add_argument("--official-gray", type=Path, default=DEFAULT_OFFICIAL_GRAY)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--solo-deteccion", action="store_true")
    modes.add_argument("--gl2-directo-perfil", choices=PROFILE_LABELS, help="Tres FITS limpios del perfil a peak 10")
    modes.add_argument("--gl2-directo-gauss", dest="gl2_directo_perfil", action="store_const", const="gaussian",
                       help="Alias para --gl2-directo-perfil gaussian")
    parser.add_argument("--previous", type=Path, default=DEFAULT_OUTPUT, help="Barrido anterior para G-L2 directo")
    args = parser.parse_args()
    if args.gl2_directo_perfil:
        profile = "gauss" if args.gl2_directo_perfil == "gaussian" else args.gl2_directo_perfil
        args.output = args.output or RESULTS / f"astro/fotometria_gl2_directo_{profile}_peak10"
        if args.output.resolve() == args.previous.resolve():
            parser.error("--output debe ser distinto de --previous")
        evaluate_profile_direct(args)
        return
    args.output = args.output or DEFAULT_OUTPUT
    files = sorted(path for path in args.data.glob("stars*.fits") if path.is_file())
    if not files:
        parser.error(f"No hay archivos stars*.fits en {args.data}")
    rows = []
    for path in files:
        y = read_fits(path)
        folder = args.output / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        reference_type = select_stars(path, y, folder)
        if not args.solo_deteccion:
            rows.extend(evaluate_field(path, y, folder, reference_type, args))
    if rows:
        with (args.output / "resumen.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("fits", "referencia_tipo", "peak", "modelo", "n_Fy", "n_Fz",
                             "mediana_Fz/Fy", "mediana_Fx/Fy", "mediana_Fx/Fz"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
