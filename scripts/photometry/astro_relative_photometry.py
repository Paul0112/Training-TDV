"""Selecciona estrellas sobre y y mide los mismos centros en todas las imágenes."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tdv_paths import DATA, OUTPUT as RESULTS

import argparse
import torch
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import sigma_clipped_stats
from astropy.io import fits
from astropy.visualization import simple_norm
from photutils.aperture import CircularAnnulus, CircularAperture, aperture_photometry
from photutils.detection import DAOStarFinder
from PIL import Image


FIELDS = {
    "m81": ("Harry_m81_clean", "M81", None),
    "m82": ("Harry_m82_clean", "M82", None),
    "m42": ("M42_clean_crop", "M42 · campo de estrellas", (635, 15, 821, 420)),
}
CONTROLS = {"gauss": "stars_gaussian_medium", "moffat": "stars_moffat_medium",
            "airy": "stars_airy_medium"}
MODELS = {"x_pp": "P-P 100k", "x_pl2": "P-L2 100k", "x_anscombe": "TDV + Anscombe"}


def load_plane(path, box):
    with Image.open(path) as im:
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= im.width and 0 <= y0 < y1 <= im.height):
                raise ValueError(f"El ROI está fuera de {path}")
        data = np.asarray(im.crop(box) if box is not None else im, dtype=float) / 255
    return data if data.ndim == 2 else data[..., 0]


def detect_stars(y, fwhm, threshold, *, min_threshold=0):
    """Misma detección sobre el fondo sigma-clipped que en plot_stars."""
    _, median, std = sigma_clipped_stats(y, sigma=3.0)
    level = max(threshold * std, min_threshold)
    if not np.isfinite(level) or level <= 0:
        raise ValueError("No se pudo estimar el umbral de detección")
    sources = DAOStarFinder(fwhm=fwhm, threshold=level)(y - median)
    if sources is None or not len(sources):
        raise ValueError("No se detectaron fuentes en la referencia")
    x_col, y_col = ("x_centroid", "y_centroid") if "x_centroid" in sources.colnames else ("xcentroid", "ycentroid")
    return np.column_stack((sources[x_col], sources[y_col]))


def photometry_val(image, positions, radius, r_in, r_out):
    """Misma suma de apertura menos fondo medio del anillo que en el notebook."""
    apertures = CircularAperture(positions, r=radius)
    annuli = CircularAnnulus(positions, r_in=r_in, r_out=r_out)
    table = aperture_photometry(image, [apertures, annuli])
    return np.asarray(table["aperture_sum_0"] - table["aperture_sum_1"] * apertures.area / annuli.area)


def plot_stars(y, positions, ids, title, output, aperture):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(y, origin="upper", cmap="gray", norm=simple_norm(y, "sqrt", percent=99))
    radius, r_in, r_out = aperture
    if len(positions):
        CircularAperture(positions, r=radius).plot(ax=ax, color="cyan", lw=1)
        CircularAnnulus(positions, r_in=r_in, r_out=r_out).plot(ax=ax, color="cyan", lw=.6, alpha=.5)
    if len(positions) <= 60:
        for i, (x, y_coord) in zip(ids, positions):
            ax.annotate(str(i), (x, y_coord), xytext=(8, 3), textcoords="offset points", color="yellow")
    ax.set_title(title)
    ax.set_axis_off()
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_flux(fluxes, ids, output):
    """Gráficos de paridad por modelo, adaptados de plot_flux."""
    fy, fz = fluxes["y"], fluxes["z"]
    values = np.concatenate(tuple(fluxes.values()))
    lo = min(0., float(values.min()))
    hi = float(values.max()) * 1.05
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for ax, (key, label) in zip(axes, MODELS.items()):
        fx = fluxes[key]
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=.9, label="Flujo conservado")
        ax.scatter(fy, fz, s=23, facecolors="none", edgecolors="#777", label="Observación z")
        ax.scatter(fy, fx, s=25, color="#176ba0", label="Reconstrucción x")
        if len(fy) <= 60:
            for i, reference, estimate in zip(ids, fy, fx):
                ax.annotate(str(i), (reference, estimate), xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Flujo de referencia F(y)", title=label)
        ax.set_aspect("equal")
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Flujo medido F(z), F(x)")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)


def load_reference(args, box):
    if args.field in CONTROLS:
        file = args.simulation_dir / f"{CONTROLS[args.field]}_clean.fits"
        return np.asarray(fits.getdata(file), dtype=np.float64)
    return load_plane(args.source / FIELDS[args.field][0] / "y.png", box)


def select(args, folder):
    control = args.field in CONTROLS
    box = args.roi if args.roi is not None else None if control else FIELDS[args.field][2]
    if control and box is not None:
        raise ValueError("Los controles usan la simulación completa")
    fwhm = args.fwhm if args.fwhm is not None else 4.0 if control else 3.0
    threshold = args.threshold if args.threshold is not None else 50.0 if control else 3.5
    aperture = tuple(args.aperture or ((6, 7.8, 8.5) if control else (6, 12, 15)))
    if not (0 < aperture[0] < aperture[1] < aperture[2]) or min(fwhm, threshold) <= 0:
        raise ValueError("Se requiere 0 < radio < r_in < r_out y fwhm y umbral positivos")
    y = load_reference(args, box)
    found = detect_stars(y, fwhm, threshold, min_threshold=0 if control else 2 / 255)
    rows = []
    for i, (x, yy) in enumerate(found, 1):
        left, top = int(np.floor(x - aperture[2])), int(np.floor(yy - aperture[2]))
        right, bottom = int(np.ceil(x + aperture[2])), int(np.ceil(yy + aperture[2]))
        fits_frame = 0 <= left and 0 <= top and right < y.shape[1] and bottom < y.shape[0]
        excluded = any(x0 <= x < x1 and y0 <= yy < y1 for x0, y0, x1, y1 in args.exclude)
        rows.append((i, float(x), float(yy), int(fits_frame and not excluded)))
    choices = np.array([[x, yy] for _, x, yy, use in rows if use], dtype=float).reshape(-1, 2)
    ids = [i for i, _, _, use in rows if use]
    with (folder / "estrellas.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "x", "y", "usar"])
        writer.writerows(rows)
    selection = dict(field=args.field, roi=box, shape=list(y.shape), aperture=aperture,
                     fwhm=fwhm, threshold=threshold, exclude=args.exclude)
    (folder / "seleccion.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    plot_stars(y, choices, ids, f"{args.field} · {len(ids)} de {len(rows)} detecciones",
               folder / "seleccion.png", aperture)
    print(f"{args.field}: {len(rows)} detecciones, {len(ids)} propuestas. Revisa {folder / 'estrellas.csv'}.")


def control_images(args, y, peak):
    from scripts.astro.denoise_astro_image import sweep_reconstructions
    from scripts.astro.sweep_astro_real import DEFAULT_OFFICIAL_GRAY, DEFAULT_PL2_GRAY, DEFAULT_PP_GRAY

    path = args.simulation_dir / f"{CONTROLS[args.field]}_noisy.fits"
    z = np.asarray(fits.getdata(path), dtype=np.float64)
    if z.shape != y.shape or not np.all(np.isfinite(z) & (z >= 0)):
        raise ValueError(f"Observación Poisson inválida: {path}")
    scale = float(y.max())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("La referencia simulada requiere un máximo positivo")
    checkpoints = dict(x_pp=args.pp_gray or DEFAULT_PP_GRAY,
                       x_pl2=args.pl2_gray or DEFAULT_PL2_GRAY,
                       x_anscombe=args.official_gray or DEFAULT_OFFICIAL_GRAY)
    images = {"y": y, "z": z}
    # Un factor común conserva los conteos no negativos y se invierte para medir flujos.
    for name, _, result in sweep_reconstructions((z / scale).astype(np.float32), (peak,), checkpoints, args.device):
        images[name] = result.astype(float) * scale
    return images


def measure(args, folder, *, plot_combined=True, images=None, input_description=None):
    selection = json.loads((folder / "seleccion.json").read_text(encoding="utf-8"))
    if selection["field"] != args.field:
        raise ValueError("La selección guardada pertenece a otro campo")
    box, aperture = selection["roi"], selection["aperture"]
    with (folder / "estrellas.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["usar"].strip() == "1"]
    if not rows:
        raise ValueError("No hay estrellas marcadas con usar=1 en estrellas.csv")
    ids = [int(row["id"]) for row in rows]
    positions = np.array([(float(row["x"]), float(row["y"])) for row in rows])
    y = load_reference(args, box) if images is None else images["y"]
    if list(y.shape) != selection["shape"] or not np.all(np.isfinite(positions)):
        raise ValueError("La selección no coincide con la imagen")
    if (np.any(positions - aperture[2] < 0)
            or np.any(positions + aperture[2] > np.array(y.shape[::-1]) - 1)):
        raise ValueError("Una apertura o anillo cae fuera de la imagen")

    control = args.field in CONTROLS
    peak = args.peak if args.peak is not None else 20 if control else 50
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("El peak debe ser positivo y finito")
    fy = photometry_val(y, positions, *aperture)
    valid = np.isfinite(fy) & (fy > 0)
    if not valid.any():
        raise ValueError("Las estrellas seleccionadas no tienen flujo positivo en y")
    if images is None:
        if control:
            if peak != 20:
                raise ValueError("Los FITS ruidosos de estos controles se generaron a peak 20")
            images = control_images(args, y, peak)
        else:
            peak_folder = args.source / FIELDS[args.field][0] / f"peak_{peak:g}"
            images = {"y": y, **{key: load_plane(peak_folder / f"{key}.png", box) for key in ("z", *MODELS)}}
    if any(image.shape != y.shape for image in images.values()):
        raise ValueError("La observación o las reconstrucciones no coinciden con la referencia")
    fluxes = {key: photometry_val(image, positions, *aperture) for key, image in images.items()}
    valid &= np.logical_and.reduce([np.isfinite(flux) for flux in fluxes.values()])
    if not valid.any():
        raise ValueError("No quedan flujos finitos con referencia positiva")
    ids, positions = np.asarray(ids)[valid], positions[valid]
    fluxes = {key: flux[valid] for key, flux in fluxes.items()}
    ratios = {key: flux / fluxes["y"] for key, flux in fluxes.items() if key != "y"}
    result = folder / f"peak_{peak:g}"
    result.mkdir(exist_ok=True)
    with (result / "flujo_por_estrella.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "x_px", "y_px", *(f"F_{k}" for k in fluxes), *(f"F_{k}/F_y" for k in ratios)])
        for i, (x, yy) in enumerate(positions):
            writer.writerow([ids[i], x, yy, *(f[i] for f in fluxes.values()), *(r[i] for r in ratios.values())])
    summary = {
        key: dict(p25=float(np.percentile(ratio, 25)), median=float(np.median(ratio)),
                  p75=float(np.percentile(ratio, 75)),
                  median_abs_pct=float(100 * np.median(np.abs(ratio - 1))))
        for key, ratio in ratios.items()
    }
    report = dict(selection=selection, peak=peak, sources=len(ids), ratios=summary,
                  input=input_description or ("original FITS; float reconstructions" if control
                                              else "exported PNG, gray or first RGB channel"))
    (result / "fotometria.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_stars(y, positions, ids, f"{args.field} · {len(ids)} estrellas medidas", result / "aperturas.png", aperture)
    if plot_combined:
        plot_flux(fluxes, ids, result / "flujo.png")
    print(f"{args.field}: {len(ids)} de {len(rows)} estrellas medidas · {result}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("detectar", "medir"))
    parser.add_argument("--field", required=True, choices=(*FIELDS, *CONTROLS))
    parser.add_argument("--source", type=Path, default=RESULTS / "astro/clean_poisson")
    parser.add_argument("--simulation-dir", type=Path, default=DATA / "fits/test")
    parser.add_argument("--output", type=Path, default=RESULTS / "astro/fotometria_revision")
    parser.add_argument("--peak", type=float, help="Por defecto 50 para campos y 20 para controles")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--exclude", nargs=4, type=int, action="append", default=[],
                        metavar=("X0", "Y0", "X1", "Y1"), help="Caja excluida en coordenadas del ROI")
    parser.add_argument("--fwhm", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--aperture", nargs=3, type=float, metavar=("R", "R_IN", "R_OUT"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--pp-gray", type=Path)
    parser.add_argument("--pl2-gray", type=Path)
    parser.add_argument("--official-gray", type=Path)
    args = parser.parse_args()
    folder = args.output / args.field
    try:
        if args.stage == "detectar":
            folder.mkdir(parents=True, exist_ok=True)
            select(args, folder)
        else:
            measure(args, folder)
    except (ValueError, OSError) as error:
        parser.error(str(error))
