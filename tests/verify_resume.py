"""Verifica 0->100 frente a 0->50 + nuevo proceso + 51->100 en CPU o CUDA."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tdv_paths import OUTPUT as RESULTS


def worker(args):
    import train
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicito CUDA pero no esta disponible")
    torch.set_num_threads(1)
    if args.device == "cpu":
        train.BATCH_SIZE, train.PATCH_SIZE = 2, 16
        original_config, original_loader = train.vnet_config, train.DataLoader

        def small_config(*positional, **kwargs):
            config = original_config(*positional, **kwargs)
            config["R"]["config"].update(num_features=4, num_scales=1, num_mb=1)
            return config

        def loader(*positional, **kwargs):
            kwargs.update(num_workers=0, persistent_workers=False)
            kwargs.pop("prefetch_factor", None)
            return original_loader(*positional, **kwargs)

        train.vnet_config, train.DataLoader = small_config, loader
        torch.compile = lambda fn, **kwargs: fn
    directory = args.output / ("continuous" if args.worker == "continuous" else "split")
    if args.exercise_guard:
        original_reject = train.rechaza_lote
        iteration = 50 if args.worker == "resumed" else 0

        def controlled_rejection(gnorm, amp, escala, ratio, abs_max, amp_max, ventana):
            nonlocal iteration
            iteration += 1
            # Rechazos a ambos lados del reinicio; rebobina en 51 con guard-seguidos=3.
            if 49 <= iteration <= 51:
                return True, float(np.median(escala)) if escala else float("nan")
            return original_reject(gnorm, amp, escala, ratio, abs_max, amp_max, ventana)

        train.rechaza_lote = controlled_rejection
    if args.worker == "resumed":
        sys.argv = ["train.py", "--resume", str(directory / "resume.pth"),
                    "--out", str(directory), "--iterations", "100"]
    else:
        sys.argv = ["train.py", "--out", str(directory), "--iterations",
                    "100" if args.worker == "continuous" else "50",
                    "--schedule-iterations", "100", "--save-resume",
                    "--lr-halve-every", "25", "--mode", "referencia", "--seed", "0",
                    "--data-root", str(args.output / "data"), "--train-splits", "train",
                    "--eval-list", str(args.output / "data/eval.txt"),
                    "--noise-type", "poisson", "--dataterm", "poisson", "--poisson-peak", "50",
                    "--variation", "--distribution", "uniform", "--noise-range", "5", "100",
                    "--steps", "10" if args.device == "cuda" else "2",
                    "--micro-batch", "16" if args.device == "cuda" else "1",
                    "--eval-every", "25", "--log-every", "25"]
        if args.exercise_guard:
            sys.argv += ["--guard-seguidos", "3"]
    train.main()


def equal(a, b, path="state"):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and torch.equal(a, b), f"Tensor distinto: {path}"
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), f"Array distinto: {path}"
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), f"Claves distintas: {path}"
        for key in a:
            equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), f"Secuencia distinta: {path}"
        for index, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f"{path}[{index}]")
    else:
        assert a == b or (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)), f"Valor distinto: {path}: {a!r} vs {b!r}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=RESULTS / "benchmark" / datetime.now().strftime("resume_verify_%Y%m%d_%H%M%S"))
    parser.add_argument("--exercise-guard", action="store_true", help="Inyecta rechazos 49-51 para verificar un rebobinado tras reanudar")
    parser.add_argument("--worker", choices=["continuous", "first", "resumed"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    if args.output.exists():
        parser.error("Usar una carpeta --output nueva para no sobrescribir verificaciones")
    args.output.mkdir(parents=True)
    size = 128 if args.device == "cuda" else 20
    for split in ("train", "val"):
        folder = args.output / "data/images" / split
        folder.mkdir(parents=True)
        for index in range(2):
            pixels = np.random.default_rng(42 + index).integers(15, 240, (size, size, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"sample{index}.png")
    (args.output / "data/eval.txt").write_text("sample0\nsample1\n")
    environment = os.environ.copy()
    if args.device == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    # Fijar antes de importar torch en los procesos nuevos.
    environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    for stage in ("continuous", "first", "resumed"):
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", stage,
                   "--device", args.device, "--output", str(args.output)]
        if args.exercise_guard:
            command.append("--exercise-guard")
        print(f"Ejecutando {stage}; log: {args.output / (stage + '.log')}", flush=True)
        with (args.output / f"{stage}.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            print((args.output / f"{stage}.log").read_text(encoding="utf-8")[-6000:])
            raise RuntimeError(f"Fallo {stage}; no lanzar aun la corrida larga")
    a, b = [torch.load(args.output / name / "resume.pth", map_location="cpu", weights_only=False)
            for name in ("continuous", "split")]
    fields = ["format", "config", "model", "optimizer", "scheduler", "iteration", "next_patch_index",
              "metadata", "rng", "guard", "history", "best_psnr", "max_grad", "traza", "psnr", "diagnostics"]
    for field in fields:
        equal(a[field], b[field], field)
    if args.exercise_guard:
        assert a["guard"]["rebobinados"] >= 1
    for filename in ("last.pth", "best.pth"):
        x, y = [torch.load(args.output / name / filename, map_location="cpu", weights_only=False)
                for name in ("continuous", "split")]
        equal(x, y, filename)
    (args.output / "verification.json").write_text(json.dumps(dict(
        passed=True, device=args.device, exercise_guard=args.exercise_guard,
        iterations=100, split_at=50, exact_fields=fields,
        excluded=["args: rutas y limite de la primera ejecucion", "elapsed_seconds", "cuda_peak_bytes"]), indent=2), encoding="utf-8")
    print(f"PASS: 0->100 == 0->50 + reinicio + 51->100, bit a bit. Resultados: {args.output}")


if __name__ == "__main__":
    main()
