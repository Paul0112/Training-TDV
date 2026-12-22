"""Autofunciones del regularizador TDV; guarda PNG, NPY y JSON.

El flujo analiza R.grad, sin utilizar fidelidad ni generar ruido.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluate import load_vnet



@torch.no_grad()
def calcular_autofuncion(model, x_init, iters=500, lr=1e-2, backtracking=True, history=None):
    """Flujo proyectado sobre la esfera; devuelve (imagen, autovalor final).
    No garantiza convergencia: comprobar el residuo final.
    """
    if iters < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("iters debe ser >= 1 y lr positivo y finito.")
    x = x_init.clone().detach()
    target = x.norm()
    if not torch.isfinite(x).all() or not torch.isfinite(target) or target <= 0:
        raise ValueError("La entrada debe ser finita y tener norma no nula.")
    step = lr
    completed = 0
    stop_reason = "iteration_limit"
    for it in range(iters):
        g = model.R.grad(x)
        lam = (g * x).sum() / x.square().sum()
        residual = g - lam * x
        step = min(lr, step * 2) if backtracking else lr
        energy = model.R.energy(x).sum() if backtracking else None
        if history is not None:
            history.append(dict(iteration=it, energy=model.R.energy(x).sum().item() if energy is None else energy.item(),
                                eigenvalue=lam.item(), residual_over_x_norm=(residual.norm()/target).item(),
                                residual_over_grad_norm=(residual.norm()/g.norm().clamp_min(torch.finfo(g.dtype).tiny)).item()))
        for attempt in range(40):
            candidate = x - step * residual
            norm = candidate.norm()
            if not torch.isfinite(candidate).all() or not torch.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"Estado no finito o norma nula en iteracion {it + 1}; revisar lr.")
            candidate = candidate * (target / norm)
            if not backtracking:
                break
            next_energy = model.R.energy(candidate).sum()
            # Exigir descenso sobre la esfera evita oscilar con un paso fijo excesivo.
            if torch.isfinite(next_energy) and next_energy <= energy - 1e-4 * (candidate-x).square().sum()/step:
                break
            step *= .5
        else:
            stop_reason = "backtracking_exhausted"
            if history is not None:
                history.pop()  # El estado final se registra abajo, sin un paso aceptado.
            print(f"Parada en iteracion {it}: backtracking agotado; se guarda el ultimo estado valido, sin declarar convergencia.", flush=True)
            break
        x = candidate
        completed = it + 1
        if history is not None:
            history[-1]['accepted_step'] = step
        if (it + 1) % 100 == 0:
            print(f"Iter {it+1}/{iters} | lambda previa={lam.item():+.4e} | "
                  f"residuo previo/||x||={(residual.norm()/target).item():.4e} | paso={step:.3g}", flush=True)
    g = model.R.grad(x)
    lam = (g * x).sum() / x.square().sum()
    if not torch.isfinite(g).all() or not torch.isfinite(lam):
        raise RuntimeError("Gradiente o autovalor final no finito.")
    if history is not None:
        residual = g - lam*x
        history.append(dict(iteration=completed, energy=model.R.energy(x).sum().item(), eigenvalue=lam.item(),
                            residual_over_x_norm=(residual.norm()/target).item(),
                            residual_over_grad_norm=(residual.norm()/g.norm().clamp_min(torch.finfo(g.dtype).tiny)).item(),
                            accepted_step=None))
        for row in history:
            row['stop_reason'] = stop_reason if row is history[-1] else ''
    return x.detach(), lam.item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="TDV", help="Etiqueta para el reporte y nombre de carpeta")
    p.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint oficial o entrenado")
    p.add_argument("--image", type=Path, default=ROOT / "data/water-castle.png")
    p.add_argument("--crop", type=int, help="Recorte central cuadrado para pruebas en CPU")
    p.add_argument("--iters", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.01, help="Paso inicial; se reduce si no disminuye la energia")
    p.add_argument("--fixed-step", action="store_true", help="Reproducir el flujo anterior sin backtracking")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32",
                   help="float64 para diagnosticar estancamiento del backtracking por redondeo")
    p.add_argument("--output", type=Path, default=ROOT / "docs/mediciones/eigenfunctions")
    args = p.parse_args()
    if args.iters < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("--iters debe ser >= 1 y --lr positivo y finito.")
    if args.crop is not None and args.crop < 1:
        p.error("--crop debe ser positivo.")
    if Path(args.model).name != args.model or args.model in (".", ".."):
        p.error("--model debe ser un nombre de carpeta simple")
    checkpoint = args.checkpoint
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = ck["config"]
    channels = config["R"]["config"]["in_channels"]
    if channels not in (1, 3):
        p.error("Solo se admiten checkpoints 2D de 1 o 3 canales.")
    model, _ = load_vnet(checkpoint, args.device)
    if config["R"].get("type") == "tdv3d":
        p.error("Este script solo admite modelos 2D")
    model.requires_grad_(False)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    model.to(dtype=dtype)
    with Image.open(args.image) as image:
        y = np.asarray(image.convert("L" if channels == 1 else "RGB"), dtype=np.float32) / 255.0
    if channels == 1:
        y = y[..., None]
    if args.crop is not None:
        h, w = y.shape[:2]
        if args.crop > min(h, w):
            p.error("--crop supera las dimensiones de la imagen.")
        top, left = (h-args.crop)//2, (w-args.crop)//2
        y = y[top:top+args.crop, left:left+args.crop]
    x_init = torch.from_numpy(np.ascontiguousarray(y.transpose(2, 0, 1)[None])).to(device=args.device, dtype=dtype)
    print(f"{args.model} | {args.device} | {tuple(x_init.shape)} | iteraciones={args.iters}", flush=True)
    started = time.perf_counter()
    history = []
    x_bar, lam = calcular_autofuncion(model, x_init, args.iters, args.lr, backtracking=not args.fixed_step, history=history)
    with torch.no_grad():
        residual = (model.R.grad(x_bar) - lam * x_bar).norm().item()
    elapsed = time.perf_counter() - started
    eigen = x_bar[0].cpu().numpy().transpose(1, 2, 0)
    crop_label = f"crop{args.crop}" if args.crop else "full"
    directory = args.output / f"{args.model}_eigenfunctions"
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{args.image.stem}_{crop_label}.png"
    report = {"model": args.model, "checkpoint": str(checkpoint.resolve()),
              "checkpoint_config": config,
              "iteration": ck.get("iteration"), "image": str(args.image.resolve()),
              "crop": args.crop, "shape_hwc": list(y.shape), "iters": args.iters,
              "iterations_completed": history[-1]['iteration'],
              "stop_reason": history[-1]['stop_reason'],
              "lr": args.lr, "device": args.device, "elapsed_seconds": elapsed,
              "dtype": args.dtype,
              "backtracking": not args.fixed_step,
              "eigenvalue": lam, "residual_norm": residual,
              "residual_over_x_norm": residual / x_bar.norm().item(),
              "residual_over_grad_norm": history[-1]['residual_over_grad_norm'],
              "initial_norm": x_init.norm().item(), "final_norm": x_bar.norm().item()}

    
    np.save(output.with_suffix(".npy"), eigen)
    with output.with_name(output.stem + '_history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # El PNG recorta para visualizar; el NPY conserva los valores originales.
    pixels = np.rint(np.clip(eigen, 0, 1) * 255).astype(np.uint8)

    if channels == 1:
        pixels = pixels[..., 0]

    Image.fromarray(pixels).save(output)

    # Parámetros y resultados.
    config_path = output.with_suffix(".json")
    config_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Imagen: {output}")
    print(f"Configuración: {config_path}")

if __name__ == "__main__":
    main()
