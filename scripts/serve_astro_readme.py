"""Sirve astro_set.md con inferencia TDV al enviar un peak para un recorte de B33.

CUDA_VISIBLE_DEVICES=1 python scripts/serve_astro_readme.py --readme docs/astro_set.md
La app escucha en loopback. Para verla desde otro equipo, reenvía el puerto
8765 por SSH. La carpeta de salida contiene latest y history.
"""

import argparse
from datetime import datetime, timezone
import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import math
import mimetypes
from pathlib import Path
import re
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit

from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
INFERENCE = ROOT / "scripts/denoise_astro_image.py"
CROPS = {
    "arm": ("arm_crop", "Brazo de nebulosidad", "brazo-de-nebulosidad"),
    "beam": ("beam_crop", "Región del haz", "region-del-haz"),
    "stars": ("stars_crop", "Campo estelar 1", "campo-estelar-1"),
    "stars-02": ("stars_crop_02", "Campo estelar 2", "campo-estelar-2"),
}
BLOCK = re.compile(r"<!-- tdv-(arm|beam|stars|stars-02):begin -->(.*?)<!-- tdv-\1:end -->", re.S)
MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable("table")


def crop_store(store, crop):
    # El haz conserva las rutas del visor inicial, incluido su historial.
    return store if crop == "beam" else store / crop


def run_peak(peak, image, stem, store, device):
    """Publica el resultado cuando el script ya escribió los tres archivos."""
    history = store / "history"
    history.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + f"_peak_{peak:g}"
    with TemporaryDirectory(dir=history, prefix=".running_") as staging_dir:
        staging = Path(staging_dir)
        result = staging / "result"
        result.mkdir()
        with (result / "run.log").open("wb") as log:
            completed = subprocess.run(
                [sys.executable, "-u", str(INFERENCE), str(image), "--peak", str(peak),
                 "--device", device, "--panels", "--residual-limit", "0.1",
                 "--output", str(result / f"{stem}.npz")],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
        if completed.returncode != 0:
            log_text = (result / "run.log").read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(log_text[-3500:] or f"TDV terminó con código {completed.returncode}.")
        for name in (f"{stem}_comparison.png", f"{stem}_residuals.png", f"{stem}.npz"):
            if not (result / name).is_file():
                raise RuntimeError(f"TDV no produjo {name}.")
        (result / "peak.txt").write_text(str(peak), encoding="utf-8")
        result.rename(history / run_id)
        # Cambiar el enlace de una vez conserva el resultado anterior mientras corre TDV.
        next_link = staging / "latest"
        next_link.symlink_to(history / run_id, target_is_directory=True)
        next_link.replace(store / "latest")


def crop_section(crop, original, store, token, error):
    stem, title, anchor = CROPS[crop]
    latest = (crop_store(store, crop) / "latest").resolve()
    panels = (f"{stem}_comparison.png", f"{stem}_residuals.png")
    if (latest / "peak.txt").is_file():
        peak = float((latest / "peak.txt").read_text(encoding="utf-8"))
        sources = [f"/latest/{crop}/{name}?v={latest.name}" for name in panels]
    else:
        peak = 50
        sources = [f"/results/b33_100k_peak50/{name}" for name in panels]
    zoom = original.partition("<!-- tdv-zoom:begin -->")[2].partition("<!-- tdv-zoom:end -->")[0]
    zoom = zoom.replace(f"../results/b33_100k_peak50/{panels[0]}", sources[0])
    error_block = f'<pre role="alert">{html.escape(error)}</pre>' if error else ""
    return f"""
<section id="{anchor}">
  <div class="controls">
    <h3>{title}</h3>
    <form method="post" action="/" onsubmit="this.querySelector('button').disabled = true; this.closest('section').querySelector('[role=status]').textContent = 'Reconstruyendo en el servidor…'">
      <input type="hidden" name="token" value="{token}">
      <input type="hidden" name="crop" value="{crop}">
      <label>Peak <input name="peak" type="number" step="any" value="{peak:g}" required></label>
      <button type="submit">Reconstruir</button>
    </form>
  </div>
  <span role="status"></span>
  <p>Paneles mostrados con peak {peak:g}. Es un supuesto de inferencia para P-P y Anscombe.</p>
  {error_block}
  <figure class="crop-observation"><img src="{sources[0]}" alt="Observación z"></figure>
  <figure class="crop-models"><img src="{sources[0]}" alt="P-P, P-L2 y TDV oficial + Anscombe"></figure>
  {zoom}
  <figure><img src="{sources[1]}" width="750" alt="Residuos de las tres reconstrucciones"></figure>
</section>
"""


def page(readme, store, token, error="", error_crop=""):
    source = readme.read_text(encoding="utf-8")
    parts = []
    end = 0
    for block in BLOCK.finditer(source):
        parts.append(MARKDOWN.render(source[end:block.start()]))
        crop, original = block.groups()
        parts.append(crop_section(crop, original, store, token, error if error_crop == crop else ""))
        end = block.end()
    parts.append(MARKDOWN.render(source[end:]))
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TDV en imágenes astronómicas</title>
<style>
html {{ background: #000; color: #eee; color-scheme: dark; }}
body {{ max-width: 75rem; margin: 2rem auto; padding: 0 1rem; font: 16px/1.55 system-ui, sans-serif; }}
a {{ color: #a8c7ff; }}
h1, h2, h3 {{ line-height: 1.25; }}
img {{ max-width: 100%; height: auto; }}
figure {{ margin: 1rem auto; text-align: center; }}
.crop-observation, .crop-models {{ position: relative; overflow: hidden; margin: .5rem auto; }}
.crop-observation {{ width: min(25%, 250px); aspect-ratio: 630 / 666; }}
.crop-models {{ width: min(75%, 750px); aspect-ratio: 1890 / 666; }}
.crop-observation img, .crop-models img {{ position: absolute; top: 0; max-width: none; }}
.crop-observation img {{ width: 400%; left: 0; }}
.crop-models img {{ width: 133.3333%; left: -33.3333%; }}
table {{ border-collapse: collapse; }}
th, td {{ padding: .25rem .5rem; border: 1px solid #a8a8a8; }}
.controls, form {{ display: flex; flex-wrap: wrap; align-items: center; gap: .75rem; }}
input[name=peak] {{ width: 6rem; }}
input, button {{ font: inherit; }}
pre {{ white-space: pre-wrap; }}
</style></head><body>{''.join(parts)}</body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "docs/mediciones",
                        help="Carpeta con las figuras estáticas de la presentación")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/mediciones/astro_live")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not args.readme.is_file():
        parser.error(f"No se encuentra el Markdown: {args.readme}")
    source = args.readme.read_text(encoding="utf-8")
    crops = {}
    for block in BLOCK.finditer(source):
        crop = block.group(1)
        stem = CROPS[crop][0]
        image = ROOT / f"datasets/fits/B33/l_3255_750s_{stem}.jpg"
        if not image.is_file():
            parser.error(f"No se encuentra el recorte: {image}")
        crops[crop] = image
    if not crops:
        parser.error("El Markdown debe contener al menos una sección con marcadores tdv-…:begin y tdv-…:end.")
    results = args.results.resolve()
    store = args.output.resolve()
    token = secrets.token_urlsafe(32)
    inference = Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def send_bytes(self, payload, media_type, status=HTTPStatus.OK):
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def send_page(self, error="", status=HTTPStatus.OK, crop=""):
            payload = page(args.readme, store, token, error, crop).encode("utf-8")
            self.send_bytes(payload, "text/html; charset=utf-8", status)

        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == "/":
                self.send_page()
                return
            if path.startswith("/results/"):
                asset = (results / path.removeprefix("/results/")).resolve()
                if not asset.is_relative_to(results):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
            elif path.startswith("/latest/"):
                crop, _, name = path.removeprefix("/latest/").partition("/")
                if crop not in crops or name not in (f"{CROPS[crop][0]}_comparison.png", f"{CROPS[crop][0]}_residuals.png"):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                asset = crop_store(store, crop) / "latest" / name
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            mime = mimetypes.guess_type(asset.name)[0]
            if mime != "image/png" or not asset.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_bytes(asset.read_bytes(), mime)

        def do_POST(self):
            if self.path != "/":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            crop = ""
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1024:
                    raise ValueError
                fields = parse_qs(self.rfile.read(size).decode("utf-8"))
                if fields.get("token") != [token]:
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return
                crop = fields.get("crop", [""])[0]
                if crop not in crops:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                peak = float(fields.get("peak", [""])[0])
                if not math.isfinite(peak) or peak <= 0:
                    raise ValueError
            except ValueError:
                if crop:
                    self.send_page("Introduce un peak positivo y finito.", HTTPStatus.BAD_REQUEST, crop)
                else:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                return
            if not inference.acquire(blocking=False):
                self.send_page("Ya hay una reconstrucción en curso.", HTTPStatus.CONFLICT, crop)
                return
            try:
                run_peak(peak, crops[crop], CROPS[crop][0], crop_store(store, crop), args.device)
            except (OSError, RuntimeError) as error:
                self.send_page(str(error), HTTPStatus.INTERNAL_SERVER_ERROR, crop)
                return
            finally:
                inference.release()
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", f"/#{CROPS[crop][2]}")
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Presentación en http://127.0.0.1:{args.port}/#region-del-haz", flush=True)
        print(f"Guardando corridas en {store}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
