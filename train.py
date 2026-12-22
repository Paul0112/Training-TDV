"""
Entrenamiento de TDV 2D sobre BSDS400. Réplica de Kobler et al. (2020), sec. 5.1.
Una iteración: 32 parches de 93x93 con flips y rotaciones -> ruido gaussiano fresco (sigma=25,
re-muestreado cada vez) -> S=10 pasos del esquema desenrollado -> ||x_S - y||^2 sobre el estado
final -> backward -> disyuntor de lotes -> Adam -> re-proyección de las restricciones.

    uv run train.py --out ../tdv-results/runs/replica
    uv run train.py --out ../tdv-results/runs/prueba --iterations 2000 --mode rapido
    uv run train.py --out ../tdv-results/runs/control --guard inf        # brazo de control, sin disyuntor
    CUDA_VISIBLE_DEVICES=1 uv run train.py --out ../tdv-results/runs/otra --seed 1     # la otra tarjeta
"""

from __future__ import annotations

import argparse
import json
import copy
import math
import os
import shutil
import sys
import random
import time
from pathlib import Path
from tdv_paths import DATA

import numpy as np
import torch
from torch.utils.data import DataLoader

from ddr.data import ImageDataset2D, PatchDataset2D, add_noise, add_noise_ciego, add_poisson_noise
from ddr.model import VNet2D
from ddr.matched_noise import sample_peaks, add_matched_noise
from ddr.training_state import atomic_save, rng_state, restore_rng, dataset_fingerprint
from evaluate import evaluate_denoising

# --- RECETA DEL PAPER (sec. 5.1) -------------------------------------------------------------
# Citado textual: "The ADAM optimizer is employed with a mini batch size of 32 using 1e5
# iterations, beta_1 = 0.9 and beta_2 = 0.999, where the initial learning rate 4e-4 is halved
# every 25000 iterations." No tocar: cambiarlos rompe la comparabilidad con el 31.53 dB.
PATCH_SIZE = 93
BATCH_SIZE = 32              # del paper; se acumula en micro-lotes, ver MICRO_BATCH
ITERATIONS = 100_000
LR = 4e-4
LR_HALVE_EVERY = 25_000
BETAS = (0.9, 0.999)
SIGMA = 25.0                 # en escala 0-255
STEPS = 10                   # S, pasos desenrollados
FEATURES, SCALES, MACRO_BLOCKS = 32, 3, 3   # TDV33

# El batch de 32 se acumula en lotes de 16: mismo gradiente, la mitad de memoria activa. Es lo que
# deja entrar `intermedio` y `referencia` sin checkpointing en los 16 GB de una 5070 Ti.
MICRO_BATCH = 16
ACUMULACION = BATCH_SIZE // MICRO_BATCH

# --- CONTROLES APRENDIDOS --------------------------------------------------------------------
DELTA_ADAM = LR / math.sqrt(1 - BETAS[1])   # = 0.01265, el paso de Adam ante un pico
T_INIT = 8 * DELTA_ADAM # Cercano a 0.1
# `ITERATIONS` es la receta publicada y no se toca. Las tandas de trabajo corren 10k: con T en
# 10 delta la PSNR llega a su mejor valor antes de la it 5000 y los eventos caen antes de la 4500.
ITERACIONES_TANDA = 10_000
LAMBDA_INIT = 0.1


# --- DISYUNTOR DE LOTES ----------------------------------------------------------------------
# Dos pruebas con trabajos distintos y un rebobinado para cuando las dos llegan tarde. Cada
# número salió de una medición; cuál, en el bloque final.
GUARD_RATIO = 5.0       # relativo: debajo de la banda 7.70-8.97x que metió a `disyuntor-100k`
GUARD_ABS = 1e4         # absoluto: cubre los tramos donde la mediana todavía no es estimable
GUARD_VENTANA = 100     # largo de la mediana móvil; el relativo se arma cuando se llena
GUARD_SEGUIDOS = 25     # rechazos seguidos que disparan el rebobinado; el máximo sano medido es 18
GUARD_RESPALDO = 250    # cada cuántas iteraciones sanas se refresca el respaldo en RAM
GUARD_LIMPIAS = 3       # sanas seguidas que exige el respaldo; el hueco dentro de un evento es 1

# --- DATASET ---------------------------------------------------------------------------------
DATA_ROOT = str(DATA / "bsds500")
TRAIN_SPLITS = ("train", "test")   # 400 imágenes; CBSD68 vive en `val` y queda fuera
EVAL_SPLIT = "val"
EVAL_LIST = str(DATA / "bsds500/cbsd68.txt")
CHANNELS = 3
NOISE_SCALE = 255.0                # sigma en niveles de 8 bits
DATA_RANGE = 1.0

# --- MODOS DE EJECUCIÓN ----------------------------------------------------------------------
MODES = {
    "rapido":     {"amp": torch.bfloat16, "tf32": False, "deterministic": False, "benchmark": True},
    "intermedio": {"amp": None,           "tf32": True,  "deterministic": False, "benchmark": True},
    "referencia": {"amp": None,           "tf32": False, "deterministic": True,  "benchmark": False},
}


# CAMBIO S/MICRO-BATCH: S se guarda en la configuración del checkpoint.
def vnet_config(t_init: float, channels: int = CHANNELS, dataterm: str = 'denoise',
                steps: int = STEPS) -> dict:
    """Config de la VNet, verificada contra los .pth oficiales."""
    config = {
        "S": steps,
        "R": {"type": "tdv", "config": {
            "in_channels": channels, "out_channels": 1,
            "num_features": FEATURES, "num_scales": SCALES, "num_mb": MACRO_BLOCKS,
            "multiplier": 1,   # los features NO se duplican al bajar de escala
        }},
        "D": {"type": dataterm, "config": {"use_prox": True}},
        "T_mode": "learned", "T": {"init": t_init, "min": 0.0, "max": 1000.0},
        "lambda_mode": "learned", "lambda": {"init": LAMBDA_INIT, "min": 0.0, "max": 1000.0},
    }
    if dataterm == "poisson":
        config["D"]["config"].update(prox_variant="stable_exact_v1", peak_scaling="none")
    return config


def rechaza_lote(gnorm: float, amp: float, escala: list[float], ratio: float, abs_max: float,
                 amp_max: float, ventana: int) -> tuple[bool, float]:
    """`True` si hay que saltarse `opt.step()`, y el centro contra el que se comparó.

    `escala` son las últimas `ventana` normas ACEPTADAS, y esta función la muta: el pico rechazado
    no entra, así que no puede subir su propio umbral. Es lo que lo distingue del clip, que
    reescala la magnitud y a eso Adam ya es invariante (`docs/bitacora.md`, 2026-09-04).
    """
    centro = float(np.median(escala)) if escala else float("nan")
    # El relativo sigue la escala de la corrida, que se mueve dos órdenes a lo largo del
    # entrenamiento; se arma recién cuando la ventana se llena, porque antes no es estimable.
    fuera = len(escala) >= ventana and gnorm > ratio * centro
    # El absoluto queda para las primeras 100 iteraciones, el único tramo sin relativo desde que
    # la ventana viaja con el respaldo, y no se puede quedar viejo porque no se estima de nada.
    # Un solo paso con NaN o inf vuelve NaN los 388k pesos, así que no pasan nunca.
    if not math.isfinite(gnorm) or gnorm > abs_max or fuera or amp > amp_max:
        return True, centro
    escala.append(gnorm)
    del escala[:-ventana]
    return False, centro


def respalda(model: torch.nn.Module, opt: torch.optim.Optimizer,
             escala: list[float]) -> tuple[dict, dict, list[float]]:
    """Copia de los 388k pesos, de `m`/`v` y de la ventana: ~4.5 MB más 800 bytes."""
    # La ventana entra acá porque es estado de la corrida igual que los momentos, y el rebobinado
    # la tiene que poder devolver.
    return copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict()), list(escala)


def rebobina(model: torch.nn.Module, opt: torch.optim.Optimizer,
             respaldo: tuple[dict, dict, list[float]], escala: list[float]) -> None:
    """Vuelve pesos, momentos y ventana al respaldo: los tres son el mismo estado. El lr no."""
    model.load_state_dict(respaldo[0])
    # `load_state_dict` adopta los tensores que recibe: sin la copia, los pasos siguientes mutan el
    # respaldo y el segundo rebobinado al mismo ya no devuelve Adam.
    lr = [g["lr"] for g in opt.param_groups]
    opt.load_state_dict(copy.deepcopy(respaldo[1]))
    # El lr es del calendario, no de la corrida: restaurarlo deshacía un halving cruzado.
    for g, valor in zip(opt.param_groups, lr):
        g["lr"] = valor
    # Borrarla dejaba el relativo desarmado 100 iteraciones justo al salir del evento.
    escala[:] = respaldo[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", required=True, help="directorio de salida")
    p.add_argument("--mode", choices=MODES, default="referencia")
    p.add_argument("--iterations", type=int, default=ITERACIONES_TANDA)
    p.add_argument("--save-resume", action="store_true", help="Guardar resume.pth completo en cada evaluacion")
    p.add_argument("--resume", help="Continuar desde resume.pth; recupera el protocolo guardado")
    p.add_argument("--schedule-iterations", type=int, default=None,
                   help="Horizonte del scheduler, por ejemplo 100000 aunque esta ejecucion termine a 50000")
    p.add_argument("--t-init", type=float, default=T_INIT)
    p.add_argument("--sigma", type=float, default=SIGMA,
                   help="sigma del ruido de entrenamiento y, siempre, el de la evaluación")
    # Candidata de la fase 2, apagada: con el default la corrida es la receta.
    p.add_argument("--sigma-max", type=float, default=0.0,
                   help="> 0 sortea sigma ~ U(--sigma-min, --sigma-max) por parche (ruido ciego)")
    p.add_argument("--sigma-min", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=2000)
    # El default es BSDS400 en color, que es la receta del paper. `--data-root` sirve para
    # cualquier árbol `<raíz>/images/<split>/` cuya extensión esté en `ddr.data.IMAGE_LOADERS`.
    p.add_argument("--data-root", default=DATA_ROOT)
    p.add_argument("--train-splits", default=",".join(TRAIN_SPLITS))
    p.add_argument("--eval-split", default=EVAL_SPLIT)
    p.add_argument("--eval-list", default=EVAL_LIST)
    p.add_argument("--channels", type=int, default=CHANNELS,
                   help="1 para escala de grises o 3 para RGB")
    # Calendario del lr. Con los defaults la lista de hitos es la del StepLR del paper; adelantar
    # el primero y acortar el paso sirve para comprimir el tramo final, que rinde 19 h por 0.01 dB.
    p.add_argument("--lr-halve-every", type=int, default=LR_HALVE_EVERY)
    p.add_argument("--lr-halve-start", type=int, default=0,
                   help="iteración del primer halving; 0 la pone en --lr-halve-every")
    p.add_argument("--lr-halvings", type=int, default=0,
                   help="cuántos halvings como máximo; 0 no pone tope")
    # `inf` no recorta y devuelve la norma igual, así que el diagnóstico sale gratis. Un umbral
    # finito es una desviación de la receta: sólo para experimentos, y anotado en la bitácora.
    p.add_argument("--clip", type=float, default=float("inf"), help="norma máxima del gradiente")
    # El disyuntor no toca la aritmética: mientras no rechace, la corrida es bit a bit la misma
    # que con `--guard inf`, y por eso el control es pareado y basta cambiar este número.
    p.add_argument("--guard", type=float, default=GUARD_RATIO,
                   help="rechaza el lote si |g| supera esta razón sobre su mediana móvil")
    p.add_argument("--guard-abs", type=float, default=GUARD_ABS,
                   help="rechaza el lote si |g| supera esta cota absoluta. `inf` la apaga")
    p.add_argument("--guard-ventana", type=int, default=GUARD_VENTANA)
    # Rebobinar no corta el bucle: la traza sigue teniendo una fila por iteración, que es lo que
    # `scripts/veredicto_precision.py` usa para separar terminada de en vuelo.
    p.add_argument("--guard-seguidos", type=int, default=GUARD_SEGUIDOS,
                   help="rechazos seguidos que disparan el rebobinado al respaldo. 0 lo apaga")
    p.add_argument("--guard-respaldo", type=int, default=GUARD_RESPALDO,
                   help="cada cuántas iteraciones sanas se refresca el respaldo")
    p.add_argument("--guard-limpias", type=int, default=GUARD_LIMPIAS,
                   help="iteraciones sanas seguidas que exige el respaldo antes de refrescarse")
    # Éste instrumenta el forward y cuesta un vjp más, así que viene apagado.
    p.add_argument("--guard-amp", type=float, default=float("inf"),
                   help="rechaza también si la amplificación adjunta ||p_0||/||p_S|| supera esto")
    p.add_argument("--checkpointing", action="store_true",
                   help="recomputa el forward en el backward: -78%% de memoria, +31%% de tiempo")

    # modificaciones para ruido poisson
    # DEBUG-12
    p.add_argument("--capturar-paso", action="store_true",
                   help="captura el rechazo más amplificado y compara tres pasos de TDV al terminar")
    p.add_argument("--noise-type", choices=["gaussian", "poisson"], default="gaussian",
                   help="modelo de ruido: gaussian (default) o poisson")
    p.add_argument("--poisson-peak", type=float, default=100.0,
                   help="peak de fotones para ruido Poisson (ej. 30, 50, 100)")

    # # #
    p.add_argument("--poisson-peak-min", type=float, default=0.0,
                   help="> 0 sortea peak ~ LogUniform(min, max) por micro-lote")
    p.add_argument("--poisson-peak-max", type=float, default=0.0)
    p.add_argument("--matched-peak-noise", action="store_true",
                   help="peak loguniforme por parche; gaussiano emparejado por MSE o P-P con fidelidad adaptada")
    p.add_argument("--variation", action="store_true", help="Variar peak Poisson o sigma gaussiano por parche")
    p.add_argument("--distribution", choices=["uniform", "loguniform"], default=None)
    p.add_argument("--noise-range", type=float, nargs=2, metavar=("MIN", "MAX"))
    # # #
    p.add_argument("--dataterm", choices=["denoise", "poisson"], default="denoise",
                   help="Término de fidelidad de datos: denoise (L2 gaussiano) o poisson")
    
    # CAMBIO S/MICRO-BATCH: Opciones de etapas y microlote; el lote efectivo sigue siendo de 32 parches.
    p.add_argument("--steps", type=int, default=STEPS, help="número S de etapas desenrolladas")
    p.add_argument("--micro-batch", type=int, default=MICRO_BATCH,
                   help=f"parches simultáneos; debe dividir el lote efectivo de {BATCH_SIZE}")
    p.add_argument("--poisson-prox", choices=["stable", "literal"],
                   help="Proximal P-P. Por defecto usa la variante estable.")
    args = p.parse_args()
    if args.poisson_prox and args.dataterm != "poisson":
        p.error("--poisson-prox requiere --dataterm poisson")
    resumed = None
    if args.resume:
        allowed = {"--resume", "--out", "--iterations"}
        if any(token.split("=")[0] not in allowed for token in sys.argv[1:] if token.startswith("--")):
            p.error("Con --resume solo indicar --out y --iterations; el resto se recupera del checkpoint")
        resume_path = Path(args.resume).resolve()
        resumed = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resumed.get("format") != "tdv_resume_v1":
            p.error("Se requiere resume.pth completo, no last.pth/best.pth")
        destination, target = args.out, args.iterations
        if not resumed["iteration"] < target <= resumed["metadata"]["schedule_iterations"]:
            p.error("El destino debe superar la iteracion guardada y no exceder el horizonte planificado")
        args = argparse.Namespace(**resumed["args"])
        args.out, args.iterations, args.resume, args.save_resume = destination, target, str(resume_path), True
        args.schedule_iterations = resumed["metadata"]["schedule_iterations"]
    schedule_iterations = args.schedule_iterations if args.schedule_iterations is not None else args.iterations
    if schedule_iterations < args.iterations:
        p.error("--schedule-iterations debe ser >= --iterations")
    if args.variation and resumed is None:
        if args.noise_range is None or args.distribution is None:
            p.error("--variation requiere --distribution y --noise-range MIN MAX")
        low, high = args.noise_range
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
            p.error("--noise-range requiere 0 <= MIN <= MAX < inf")
        if (args.noise_type == "poisson" or args.distribution == "loguniform") and low <= 0:
            p.error("Poisson y loguniform requieren MIN > 0")
        if args.matched_peak_noise or args.poisson_peak_min != 0 or args.poisson_peak_max != 0 or args.sigma_min != 0 or args.sigma_max != 0:
            p.error("No combinar --variation con los limites antiguos ni --matched-peak-noise")
        if args.noise_type == "poisson":
            args.matched_peak_noise = True
            args.poisson_peak_min, args.poisson_peak_max = low, high
        else:
            if args.dataterm != "denoise":
                p.error("Variacion gaussiana requiere --dataterm denoise")
            args.sigma_min, args.sigma_max = low, high
            if high <= 0:
                p.error("El rango gaussiano debe tener MAX > 0")
    elif resumed is None and (args.noise_range is not None or (args.distribution is not None and not args.matched_peak_noise)):
        p.error("--distribution/--noise-range requieren --variation (o --distribution con --matched-peak-noise)")
    args.distribution = args.distribution or "loguniform"
    if args.steps < 1:
        p.error("--steps debe ser positivo")
    if args.micro_batch < 1 or BATCH_SIZE % args.micro_batch:
        p.error(f"--micro-batch debe ser un divisor positivo de {BATCH_SIZE}")
    acumulacion = BATCH_SIZE // args.micro_batch
    if args.sigma_max > 0 and not 0 <= args.sigma_min <= args.sigma_max:
        p.error(f"--sigma-min {args.sigma_min:g} tiene que estar en [0, --sigma-max "
                f"{args.sigma_max:g}]")
    if not math.isfinite(args.poisson_peak) or args.poisson_peak <= 0:
        p.error("--poisson-peak debe ser positivo y finito")
    if args.poisson_peak_min != 0 or args.poisson_peak_max != 0:
        if not 0 < args.poisson_peak_min <= args.poisson_peak_max < math.inf:
            p.error("los límites de peak deben cumplir 0 < min <= max < inf")
        if args.dataterm == "poisson" and not args.matched_peak_noise:
            p.error("P-P usa peak fijo y lambda sin escalado; deja ambos límites en 0")
    if args.matched_peak_noise:
        if not 0 < args.poisson_peak_min <= args.poisson_peak_max < math.inf:
            p.error("--matched-peak-noise requiere limites de peak positivos")
        if args.sigma_max != 0 or args.sigma_min != 0 or args.capturar_paso:
            p.error("El ensayo emparejado no combina sigma uniforme ni --capturar-paso")
        if args.noise_type == "gaussian" and args.dataterm != "denoise":
            p.error("Ensayo emparejado gaussiano requiere fidelidad denoise")

    mode = MODES[args.mode]
    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- BACKEND: semillas, determinismo y precisión de las operaciones fp32 -------------------
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = mode["benchmark"]
    if mode["deterministic"]:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # cuDNN trae TF32 encendido de fábrica: una corrida "fp32" no es IEEE salvo que se apague a
    # mano, y en esta red las convoluciones son casi todo.
    precision = "tf32" if mode["tf32"] else "ieee"
    torch.backends.cudnn.conv.fp32_precision = precision
    torch.backends.cuda.matmul.fp32_precision = precision

    # --- MODELO -------------------------------------------------------------------------------
    # CAMBIO S/MICRO-BATCH: Construye la red con las etapas solicitadas.
    config = vnet_config(args.t_init, args.channels, dataterm=args.dataterm, steps=args.steps)
    if args.dataterm == "poisson":
        if resumed is not None:
            variant = resumed["config"]["D"]["config"].get("prox_variant", "stable_exact_v1")
        else:
            variant = "literal_v1" if args.poisson_prox == "literal" else "stable_exact_v1"
        config["D"]["config"]["prox_variant"] = variant
    if args.matched_peak_noise:
        config["noise_training"] = dict(protocol="matched_mse_v1", noise_type=args.noise_type, peak_min=args.poisson_peak_min,
                                        peak_max=args.poisson_peak_max, unit="patch", distribution=args.distribution,
                                        gaussian_sigma="255*sqrt(mean(clean)/peak)")
        if args.dataterm == "poisson":
            config["D"]["config"].update(peak_scaling="relative", peak_reference=args.poisson_peak)
    elif args.variation and args.noise_type == "gaussian":
        config["noise_training"] = dict(protocol="variable_sigma_v1", noise_type="gaussian",
                                        sigma_min=args.sigma_min, sigma_max=args.sigma_max,
                                        unit="patch", distribution=args.distribution)
    if args.noise_type == "poisson":
        config["observation"] = {"noise_type": "poisson", "peak": args.poisson_peak,
                                 "clip_noisy": False}
    model = VNet2D(config, efficient=args.checkpointing).to(device)
    if resumed is not None:
        if config != resumed["config"]:
            p.error("La configuracion del modelo no coincide con el checkpoint")
        model.load_state_dict(resumed["model"], strict=True)
    # Se compila el MÉTODO R.grad, no el módulo: `forward` no lo invoca nadie en el bucle, así que
    # compilar el módulo es un no-op silencioso. Compilar el método además deja el state_dict sin
    # prefijo `_orig_mod.`, de modo que el checkpoint sigue siendo intercambiable con los oficiales.
    model.R.grad = torch.compile(model.R.grad, dynamic=False)

    # --- DATOS --------------------------------------------------------------------------------
    train_set = PatchDataset2D.from_root(
        args.data_root, tuple(args.train_splits.split(",")), patch_size=PATCH_SIZE,
        channels=args.channels, length=args.iterations * BATCH_SIZE, seed=args.seed * 100,
    )
    # CAMBIO S/MICRO-BATCH: El cargador entrega un microlote por vez.
    first_patch = resumed["next_patch_index"] if resumed is not None else 0
    if resumed is not None and first_patch != resumed["iteration"] * BATCH_SIZE:
        p.error("El indice de parche no corresponde a la iteracion y batch efectivo")
    loader = DataLoader(train_set, batch_size=args.micro_batch, shuffle=False, drop_last=True,
                        **({"sampler": range(first_patch, len(train_set))} if resumed is not None else {}),
                        num_workers=16, pin_memory=(device.type == "cuda"),
                        persistent_workers=True, prefetch_factor=4)
    names = [l.strip() for l in Path(args.eval_list).read_text().splitlines() if l.strip()]
    eval_set = ImageDataset2D.from_root(args.data_root, args.eval_split, args.channels, names)

    # --- OPTIMIZADOR --------------------------------------------------------------------------
    # Un solo grupo y un solo lr, que es la receta literal. Bajar el lr de T y lambda por separado
    # se probó y creó un modo de fallo nuevo (docs/bitacora.md, v2/v3): no repetirlo.
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=BETAS)
    # Hitos explícitos en vez de StepLR: con los defaults la lista es 25k/50k/75k/100k y el lr
    # vale lo mismo iteración por iteración, pero así el primer halving se puede adelantar.
    primero = args.lr_halve_start or args.lr_halve_every
    hitos = list(range(primero, schedule_iterations + 1, args.lr_halve_every))
    if args.lr_halvings:
        hitos = hitos[:args.lr_halvings]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=hitos, gamma=0.5)
    if resumed is not None:
        opt.load_state_dict(resumed["optimizer"])
        sched.load_state_dict(resumed["scheduler"])

    #noise_gen = torch.Generator(device="cpu").manual_seed(args.seed * 100 + 1)
    noise_gen = torch.Generator(device=device).manual_seed(args.seed * 100 + 1)
    peak_gen = torch.Generator(device="cpu").manual_seed(args.seed * 100 + 2)
    resume_metadata = None
    if args.save_resume:
        resume_metadata = dict(
            train_fingerprint=dataset_fingerprint(train_set),
            eval_fingerprint=dataset_fingerprint(eval_set),
            eval_names=[str(path) for path in eval_set.files],
            patch_size=PATCH_SIZE, batch_size=BATCH_SIZE, micro_batch=args.micro_batch,
            patch_seed=train_set.seed, patch_augment=train_set.augment,
            lr=LR, betas=BETAS, data_range=DATA_RANGE, noise_scale=NOISE_SCALE,
            torch_version=str(torch.__version__), numpy_version=np.__version__,
            cuda_version=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
            device=str(device), device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            mode=dict(mode), deterministic=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            schedule_iterations=schedule_iterations)
        if resumed is not None:
            differences = [key for key in resume_metadata if resume_metadata[key] != resumed["metadata"].get(key)]
            if differences:
                p.error("Reanudacion incompatible; cambiaron: " + ", ".join(differences))

    mide_amp = math.isfinite(args.guard_amp)

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    # CAMBIO S/MICRO-BATCH: Muestra las etapas y cuántos microlotes forman el lote efectivo.
    print(f"parámetros: {sum(p.numel() for p in model.parameters()):,} | "
          f"S={args.steps} | batch {BATCH_SIZE} = {acumulacion}x{args.micro_batch} | modo {args.mode} | "
          f"datos {args.data_root} ({args.channels}ch, {len(train_set.images)} imgs, "
          f"{len(eval_set)} de eval) | hitos lr {hitos} | "
          f"T_init={args.t_init:g} | lambda_init={LAMBDA_INIT:g} | "
          + (f"sigma~U({args.sigma_min:g}, {args.sigma_max:g}) | " if args.sigma_max > 0 else "")
          + f"clip={args.clip:g} | "
          f"guard={args.guard:g}x mediana({args.guard_ventana}) | abs={args.guard_abs:g} | "
          f"rebobina a los {args.guard_seguidos} seguidos | respaldo tras "
          f"{args.guard_limpias} limpias | guard_amp={args.guard_amp:g}"
          + ("  [checkpointing]" if args.checkpointing else ""), flush=True)

    # --- BUCLE --------------------------------------------------------------------------------
    # `traza` guarda por iteración lo que el log cada N no alcanza a ver: las divergencias pasan
    # dentro de una sola iteración y el post-mortem necesita esa resolución.
    history, best_psnr, max_grad, t0 = [], 0.0, 0.0, time.time()
    escala, rechazos, seguidos, max_seguidos = [], 0, 0, 0
    respaldo, it_respaldo, rebobinados, limpias = None, 0, 0, 0
    # Las seis primeras columnas no se mueven de lugar: ocho `scripts/` las leen por posición.
    traza = np.zeros((args.iterations, 10), dtype=np.float64)
    start_iteration = 1
    elapsed_before = 0.
    if resumed is not None:
        history, best_psnr = resumed["history"], resumed["best_psnr"]
        max_grad = resumed["max_grad"]
        guard = resumed["guard"]
        escala, rechazos, seguidos, max_seguidos = (guard[k] for k in ("escala", "rechazos", "seguidos", "max_seguidos"))
        respaldo, it_respaldo, rebobinados, limpias = (guard[k] for k in ("respaldo", "it_respaldo", "rebobinados", "limpias"))
        traza[:resumed["iteration"]] = resumed["traza"]
        start_iteration = resumed["iteration"] + 1
        elapsed_before = resumed["elapsed_seconds"]
    # loss T dT lambda dlambda |g| centro amp rechazado rebobinado
    # La 7 es `amp` igual que en las trazas de 30 columnas de `scripts/measure_traza_adjunta.py`,
    # así que `traza[:, 7]` significa lo mismo en los dos formatos.
    # DEBUG-5
    def resumen(t):
        t = t.detach().float()
        return dict(media=t.mean().item(), minimo=t.amin().item(), maximo=t.amax().item(),
                    ceros=(t == 0).float().mean().item(), no_finitos=(~t.isfinite()).sum().item())
    def observar(nombre, t, backward=True):
        if nombre == "x_in":
            etapas.append({})
        fila = etapas[-1]
        fila[nombre] = resumen(t)
        if backward and t.requires_grad:
            def guardar(g):
                g = g.detach().float()
                fila["grad_" + nombre] = dict(norma=g.norm().item(), max_abs=g.abs().amax().item())
            t.register_hook(guardar)
    ruta_debug = out / "diagnostico.jsonl"
    if resumed is None:
        ruta_debug.touch(exist_ok=False)
    else:
        source = Path(args.resume).parent
        original_debug = source / "diagnostico.jsonl"
        if not original_debug.is_file():
            p.error("Conservar diagnostico.jsonl junto a resume.pth")
        # El checkpoint puede preceder al final del log si hubo una interrupcion.
        if source.resolve() != out.resolve():
            if ruta_debug.exists():
                p.error("La carpeta destino ya contiene diagnostico.jsonl")
            shutil.copyfile(original_debug, ruta_debug)
            for name in ("best.pth", "evento_paso.pth"):
                if (source / name).is_file():
                    shutil.copyfile(source / name, out / name)
        with ruta_debug.open("rb+") as stream:
            for _ in range(resumed["iteration"]):
                if not stream.readline():
                    p.error("El diagnostico es mas corto que el checkpoint")
            stream.truncate()
    # DEBUG-13
    control_previo = None
    mayor_amplificacion = 1.0
    if resumed is not None:
        control_previo = resumed["diagnostics"]["control_previo"]
        mayor_amplificacion = resumed["diagnostics"]["mayor_amplificacion"]
    ruta_evento = out / "evento_paso.pth"
    lotes = iter(loader)
    if resumed is not None:
        restore_rng(resumed["rng"], noise_gen, peak_gen)
        print(f"Reanudado: siguiente iteracion {start_iteration}, siguiente parche {first_patch}", flush=True)

    for it in range(start_iteration, args.iterations + 1):
        # Los micro-lotes se acumulan antes del paso: el batch efectivo es BATCH_SIZE y el
        # gradiente es el mismo que procesándolo entero, porque ninguna capa acopla muestras.
        opt.zero_grad(set_to_none=True)
        perdida = torch.zeros((), device=device)
        p0, pS = torch.zeros((), device=device), torch.zeros((), device=device)
        # DEBUG-6
        micros = []
        if args.capturar_paso:
            muestras = []
        # CAMBIO S/MICRO-BATCH: Procesa todos los microlotes antes de decidir el paso de Adam.
        for _ in range(acumulacion):
            # El ruido se suma en CPU antes de subir: una transferencia por tensor en vez de tres.
            lote = next(lotes)
            clean = lote.to(device, non_blocking=True)

            if args.matched_peak_noise:
                current_peak = sample_peaks(clean.shape[0], args.poisson_peak_min,
                                            args.poisson_peak_max, peak_gen, device, args.distribution)
                noisy, matched_sigma = add_matched_noise(clean, current_peak, args.noise_type, noise_gen)
            elif args.noise_type == 'poisson':
                if args.poisson_peak_max > 0:
                    # peaks randoms
                    u = float(torch.rand(1, device=device, generator=noise_gen).item())
                    log_min = math.log10(args.poisson_peak_min)
                    log_max = math.log10(args.poisson_peak_max)
                    current_peak = 10.0 ** (log_min + u * (log_max - log_min))
                else:
                    current_peak = args.poisson_peak
                noisy = add_poisson_noise(clean, peak=current_peak, generator=noise_gen)

            elif args.variation and args.noise_type == "gaussian":
                sigmas = sample_peaks(clean.shape[0], args.sigma_min, args.sigma_max,
                                      peak_gen, device, args.distribution)
                noisy = clean + (sigmas / NOISE_SCALE) * torch.randn(
                    clean.shape, device=device, dtype=clean.dtype, generator=noise_gen)
            elif args.sigma_max > 0:
                noisy = add_noise_ciego(clean, args.sigma_min, args.sigma_max, noise_gen, NOISE_SCALE)[0]
            else:
                noisy = add_noise(clean, args.sigma, noise_gen, NOISE_SCALE)

            # Materializar `dL/dx_0` cuesta un vjp más por el paso 0. Medido el 2026-10-03
            # sobre 120 iteraciones en `referencia`: no mueve la trayectoria ni un bit.
            # DEBUG-7
            etapas = []
            micros.append(dict(clean=resumen(clean), noisy=resumen(noisy), etapas=etapas,
                               mse_ruido=(noisy - clean).square().mean().item()))
            if args.matched_peak_noise:
                micros[-1].update(peaks=current_peak.flatten().tolist(),
                                  sigmas_equivalentes=matched_sigma.flatten().tolist())
            model.D.observe = observar
            if mide_amp:
                noisy.requires_grad_(True)

            with torch.autocast(device.type, dtype=mode["amp"], enabled=mode["amp"] is not None):
                #states = model(noisy, noisy)
                states = model(noisy, noisy, peak=current_peak if args.noise_type == 'poisson' else None)
                loss = (states[-1].float() - clean.float()).pow(2).flatten(1).sum(1).mean()

            # CAMBIO S/MICRO-BATCH: Cada microlote aporta su fracción del gradiente del lote.
            (loss / acumulacion).backward()
            # DEBUG-14
            if args.capturar_paso:
                muestras.append(dict(it=it, micro=len(muestras) + 1, clean=clean.detach(),
                                     noisy=noisy.detach(), loss=loss.item(),
                                     grad_x=[e["grad_x_out"]["norma"] for e in etapas]))
            # DEBUG-8
            del model.D.observe
            # CAMBIO S/MICRO-BATCH: Promedia la pérdida y escala las normas diagnósticas según el microlote.
            perdida += loss.detach() / acumulacion
            # `forward` devuelve los estados APILADOS, así que `states[-1]` es una vista nueva en
            # cada indexado y `retain_grad` se le pegaría a un temporal. No hace falta: de la
            # pérdida sale `p_S = 2(x_S − clean)/(MICRO_BATCH·ACUMULACION)` en forma cerrada.
            if mide_amp:
                p0 += noisy.grad.norm() / acumulacion
                pS += 2 * (states[-1].detach().float() - clean.float()).norm() / (
                    args.micro_batch * acumulacion ** 2)

        # Devuelve la norma ANTES de recortar, que es la que sirve de diagnóstico.
        # DEBUG-9
        antes = {n: p.detach().clone() for n, p in model.named_parameters()}
        grad = {n: p.grad.detach().float().norm().item()
                for n, p in model.named_parameters() if p.grad is not None}
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()

        amp = (p0 / pS).item() if mide_amp else float("nan")
        rechazado, centro = rechaza_lote(gnorm, amp, escala, args.guard, args.guard_abs,
                                         args.guard_amp, args.guard_ventana)

        # antes del paso: los valores que produjeron esta pérdida
        traza[it - 1, :5] = torch.stack((perdida, model.T.detach(), model.T.grad,
                                         model.lmbda.detach(), model.lmbda.grad)).cpu().numpy()

        # El lote rechazado no da el paso, y por eso el pico no entra en `m` ni en `v`. El resto
        # sigue: el lote ya se consumió, así que el calendario del lr no se detiene.
        # DEBUG-15
        if args.capturar_paso:
            if rechazado:
                for muestra in muestras:
                    gx = muestra["grad_x"]
                    razon = gx[0] / gx[-1] if gx[-1] > 0 else 0.0
                    if razon > mayor_amplificacion:
                        # CAMBIO S/MICRO-BATCH: Guarda el factor de acumulación empleado para obtener el gradiente.
                        captura = dict(config=config, model=model.state_dict(), evento=muestra,
                                       control=control_previo, amplificacion=razon,
                                       norma_lote=gnorm, acumulacion=acumulacion)
                        temporal = ruta_evento.with_suffix(".tmp")
                        torch.save(captura, temporal)
                        temporal.replace(ruta_evento)
                        mayor_amplificacion = razon
            else:
                # Primer microlote del último lote aceptado, antes del evento.
                control_previo = muestras[0]
        if not rechazado:
            opt.step()
        sched.step()
        model.project_()   # media cero y norma <=1 en K1, positividad de T y lambda

        # DEBUG-10
        cambio = {n: (p.detach() - antes[n]).float().norm().item()
                  for n, p in model.named_parameters()}
        del antes
        # Rechazar llega tarde cuando los pesos ya están en la cuenca mala: `‖g‖` se mide en los
        # pesos de ahora, así que dice dónde está la corrida, no a dónde la lleva el paso. El
        # rebobinado es la única salida que no corta el bucle, y cortarlo invertiría la censura.
        rebobinado = False
        if rechazado:
            rechazos += 1
            seguidos, limpias = seguidos + 1, 0
            max_seguidos = max(max_seguidos, seguidos)
            if respaldo is not None and 0 < args.guard_seguidos <= seguidos:
                rebobina(model, opt, respaldo, escala)
                rebobinados, seguidos, rebobinado = rebobinados + 1, 0, True
                print(f"[{it:6d}] REBOBINADO a la it {it_respaldo} "
                      f"({rebobinados} en lo que va) |g|={gnorm:.3g}", flush=True)
            elif seguidos <= 3 or seguidos % 1000 == 0:
                print(f"[{it:6d}] LOTE RECHAZADO |g|={gnorm:.1f} mediana={centro:.1f} "
                      f"amp={amp:.3g} loss={perdida.item():.3f} (seguidos {seguidos})", flush=True)
        else:
            seguidos = 0
            limpias += 1
            # Una iteración sana no alcanza: dentro de una excursión letal hay lotes aceptados
            # —hueco máximo 1, medido—, así que el respaldo pide `guard_limpias` seguidas. Y se
            # cuenta desde el último, no por múltiplos de `it`: con múltiplos, una corrida que se
            # daña antes del primero se queda sin respaldo para siempre.
            if limpias >= args.guard_limpias and (
                    respaldo is None or it - it_respaldo >= args.guard_respaldo):
                respaldo, it_respaldo = respalda(model, opt, escala), it

        traza[it - 1, 5:] = (gnorm, centro, amp, rechazado, rebobinado)
        # DEBUG-11
        registro = dict(it=it, micros=micros, loss=perdida.item(), norma=gnorm,
                        grad=grad, cambio_tras_proyeccion=cambio, rechazo=bool(rechazado),
                        rebobinado=bool(rebobinado))
        with ruta_debug.open("a", encoding="utf-8") as archivo:
            archivo.write(json.dumps(registro) + "\n")
        if rechazado or it % 50 == 0:
            print(f"[debug {it}] norma={gnorm:.3g} rechazo={rechazado}", flush=True)
        max_grad = max(max_grad, gnorm)

        if it % args.log_every == 0:
            # `corr` = corrección hecha en unidades del ruido, sobre el último micro-lote. ~1 es
            # denoising sano; >1 es sobre-corregir, y muy por encima es que la red amplifica.
            with torch.no_grad():
                corr = ((states[-1] - states[0]).norm() / (noisy - clean).norm()).item()
            eta = (time.time() - t0) / (it - start_iteration + 1) * (args.iterations - it) / 3600
            print(f"[{it:6d}/{args.iterations}] loss={perdida.item():8.3f} "
                  f"lr={sched.get_last_lr()[0]:.2e} "
                  f"T={model.T.item():.5f} lambda={model.lmbda.item():.5f} "
                  f"|g|={gnorm:.1f} max|g|={max_grad:.3g} corr={corr:.3f} rech={rechazos} "
                  f"reb={rebobinados} ({eta:.1f}h restantes)", flush=True)
            max_grad = 0.0

        if it % args.eval_every == 0 or it == args.iterations:
            model.eval()
            # El sigma de referencia es args.sigma, no SIGMA: se evalúa donde se entrena.
            report = evaluate_denoising(model, eval_set, args.sigma, args.sigma, device,
                                        data_range=DATA_RANGE, noise_scale=NOISE_SCALE, noise_type= args.noise_type, poisson_peak= args.poisson_peak)
            model.train()
            dB = report["psnr_denoised"]
            history.append({"iteration": it, "psnr": dB,
                            "T": model.T.item(), "lambda": model.lmbda.item()})
            (out / "history.json").write_text(json.dumps(history, indent=2))

            np.save(out / "traza.npy", traza[:it])
            payload = {"config": config, "model": model.state_dict(), "iteration": it,
                       "psnr": dB, "optimizer": opt.state_dict()}
            torch.save(payload, out / "last.pth")
            if dB > best_psnr:
                best_psnr = dB
                torch.save(payload, out / "best.pth")
            print(f"    eval PSNR={dB:.3f} dB ({report['num_images']} imgs)"
                  + ("  *mejor*" if dB == best_psnr else ""), flush=True)
            if args.save_resume:
                # Frontera de iteracion: Adam/scheduler/proyeccion/proteccion y evaluacion completos.
                # Los parches dependen solo de (seed, indice); no se reanudan las colas prefetched.
                complete = dict(
                    format="tdv_resume_v1", config=config, model=model.state_dict(),
                    optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                    iteration=it, next_patch_index=it * BATCH_SIZE,
                    args=dict(vars(args)), metadata=resume_metadata,
                    rng=rng_state(noise_gen, peak_gen),
                    guard=dict(escala=escala, rechazos=rechazos, seguidos=seguidos,
                               max_seguidos=max_seguidos, respaldo=respaldo,
                               it_respaldo=it_respaldo, rebobinados=rebobinados, limpias=limpias),
                    history=history, best_psnr=best_psnr, max_grad=max_grad,
                    traza=traza[:it].copy(), psnr=dB,
                    diagnostics=dict(control_previo=control_previo,
                                     mayor_amplificacion=mayor_amplificacion),
                    elapsed_seconds=elapsed_before + time.time() - t0,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
                atomic_save(complete, out / "resume.pth")

    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    horas = (elapsed_before + time.time() - t0) / 3600
    # El estado se escribe, no se deduce: contar filas de traza confunde «terminó» con «la
    # mataron», y `scripts/veredicto_precision.py` leería una corrida muerta como censurada viva.
    (out / "estado.json").write_text(json.dumps({
        "terminada": True, "iteraciones_pedidas": args.iterations,
        "iteraciones_hechas": args.iterations, "mejor_psnr": best_psnr,
        "psnr_final": history[-1]["psnr"] if history else None,
        "rechazos": rechazos, "max_seguidos": max_seguidos, "rebobinados": rebobinados,
        "horas": round(horas, 3), "vram_pico_gb": round(peak, 2)}, indent=2))
    print(f"\nmejor PSNR: {best_psnr:.3f} dB | {horas:.2f} h | "
          f"VRAM pico {peak:.2f} GB | lotes rechazados {rechazos} de {args.iterations} "
          f"(máx. seguidos {max_seguidos}) | rebobinados {rebobinados}", flush=True)


    # DEBUG-16
    if args.capturar_paso:
        resultados = []
        if mayor_amplificacion > 1:
            captura = torch.load(ruta_evento, map_location="cpu", weights_only=True)
            model.load_state_dict(captura["model"])
            t_evento = model.T.detach().clone()
            model.D.observe = observar
            for tipo in ("evento", "control"):
                muestra = captura[tipo]
                if muestra is None:
                    continue
                clean = muestra["clean"].to(device)
                noisy = muestra["noisy"].to(device).requires_grad_(mide_amp)
                for factor in (1.0, 0.75, 0.5):
                    with torch.no_grad():
                        model.T.copy_(t_evento * factor)
                    model.zero_grad(set_to_none=True)
                    etapas = []
                    with torch.autocast(device.type, dtype=mode["amp"], enabled=mode["amp"] is not None):
                        ultimo = model(noisy, noisy)[-1]
                        loss = (ultimo.float() - clean.float()).square().flatten(1).sum(1).mean()
                    # CAMBIO S/MICRO-BATCH: Reproduce la escala del backward usada al capturar el microlote.
                    (loss / acumulacion).backward()
                    gx = [e["grad_x_out"]["norma"] for e in etapas]
                    fila = dict(tipo=tipo, it=muestra["it"], micro=muestra["micro"],
                                factor=factor, h=model.T.item()/model.S,
                                tau_D=model.lmbda.item()/model.S, loss=loss.item(),
                                amplificacion=gx[0]/gx[-1] if gx[-1] > 0 else None, etapas=etapas)
                    if tipo == "evento" and factor == 1:
                        fila["reproduce_original"] = bool(np.allclose(gx, muestra["grad_x"], rtol=1e-4, atol=1e-7)
                                                         and math.isclose(loss.item(), muestra["loss"], rel_tol=1e-5, abs_tol=1e-7))
                    resultados.append(fila)
            del model.D.observe
        informe = dict(estado="medido" if resultados else "sin rechazo con amplificación > 1",
                       resultados=resultados)
        (out / "sensibilidad_paso.json").write_text(json.dumps(informe, indent=2))


if __name__ == "__main__":
    main()

'''
# --- BUCLE -----------------------------------------------------------------------------------
# Cómo se corre y cada bandera, en el README. `main()` arma modelo, datos, Adam y los hitos del lr,
# y repite `--iterations` veces:
#   1. Dos micro-lotes de MICRO_BATCH = 16 parches de 93x93 con flips y rotaciones: los 32 del
#      paper con la mitad de memoria y el mismo gradiente, porque ninguna capa mezcla muestras.
#   2. Ruido gaussiano nuevo sobre cada parche limpio `y`; la imagen ruidosa `z` es también x_0.
#   3. S = 10 pasos x_s = prox(x_{s-1} − (T/S)·∇R(x_{s-1})): R es la energía TDV aprendida, y el
#      prox, (x + (λ/S)·z)/(1 + λ/S), tira hacia `z` con peso λ/S.
#   4. Pérdida ‖x_S − y‖², sumada por imagen y promediada sobre el lote: sólo cuenta x_S.
#   5. Backward. `clip_grad_norm_` devuelve ‖g‖, la norma global del gradiente (con `--clip inf`
#      no recorta), y con ella el disyuntor decide si hay paso de Adam. El lr avanza igual.
#   6. `model.project_()`: cada filtro de K1, la primera convolución, con media cero y norma ≤ 1,
#      que es la restricción del paper; T y λ recortados a [0, 1000], el rango del `config` oficial.
#   7. Una fila de traza; cada `--log-every`, una línea de log; cada `--eval-every`, evaluación.
# El bucle no tiene `break` ni chequeo de NaN: una corrida que estalla sigue hasta la última
# iteración, y sólo ahí se escribe `estado.json`. Si ese archivo falta, se cortó desde afuera.

---------------------------------------------------------------------------------------------------

# --- CONTROLES APRENDIDOS --------------------------------------------------------------------
# T es el tiempo de parada: el largo total del descenso, repartido en S pasos de T/S. λ (`lmbda`)
# es el peso del término de datos. Se aprenden junto con los pesos y tienen pared en 0: con T = 0
# el esquema devuelve `z` sin tocar; λ = 0 apaga el término de datos y al checkpoint oficial le
# cuesta 0.033 dB (`docs/mediciones/lambda-sensibilidad.txt`).
# δ_Adam = lr/√(1−β₂) = 0.01265 es lo que Adam mueve un parámetro ante un pico de cualquier tamaño,
# en régimen (t ≫ 1/(1−β₂) = 1000). La «regla 2-δ» (arrancar en 2·δ_Adam o más) se retiró el
# 2026-10-12: el 2 era una elección y no predijo nada. `tests/test_recipe.py` la sigue pidiendo a
# T_INIT y LAMBDA_INIT como higiene. Ningún init es del paper.
# T_INIT = 8·δ_Adam ≈ 0.1012: con él, una corrida de 10⁵ iteraciones en `referencia` llega a
# 31.547 dB en CBSD68, contra 31.53 publicado. Entre 2·δ y 10·δ la PSNR no se mueve de forma
# medible (0.015 dB a 10 000 iteraciones): `T_init` cambia cuántos estallidos hay que contener.

---------------------------------------------------------------------------------------------------

# --- DISYUNTOR DE LOTES ----------------------------------------------------------------------
# ‖g‖ vale ~10² en una corrida sana; de una iteración a la otra puede saltar 400×, y llega a ~10¹³.
# No es un bug —los tests comparan el gradiente con autograd—: unos pocos lotes de ‖g‖ moderado
# llevan los pesos a una cuenca mala, donde todo lote da un ‖g‖ enorme y de la que no se sale solo.
# Un rechazo saltea `opt.step()`: el lote no entra en `m` ni `v`, los promedios móviles de Adam del
# gradiente y de su cuadrado. Un clip no alcanza: Adam divide `m` por `√v` y la escala se cancela.
# `rechaza_lote` rechaza si ‖g‖ no es finito, si pasa GUARD_ABS, si pasa GUARD_RATIO veces la
# mediana de las últimas GUARD_VENTANA normas aceptadas (con la ventana llena), o si `amp` pasa
# `--guard-amp`. Sin rechazos no toca la aritmética, y ninguna bandera deja pasar un ‖g‖ no finito.
#   GUARD_RATIO = 5      los lotes que meten a una corrida en la cuenca mala van a 7.70–8.97 veces
#                        la mediana (tres medidos). 5 queda debajo; rechaza el 0.15 % de los sanos.
#   GUARD_VENTANA = 100  mediana y no media exponencial: al arrancar, ‖g‖ sube de ~26 a ~830 en
#                        doce iteraciones y una EMA lo rechazaría. Un pico no sube su propio umbral.
#   GUARD_ABS = 1e4      la única prueba armada en las 100 primeras iteraciones. Separa excursiones
#                        que se resuelven solas (≤ 6 113) de las que no (≥ 1.97·10⁵).
# Rechazar llega un paso tarde: ‖g‖ se mide en los pesos de ahora. Por eso `respalda` copia en RAM
# pesos, `m`, `v` y ventana (~4.5 MB) tras GUARD_LIMPIAS = 3 aceptadas seguidas —en un estallido
# hay aceptadas sueltas— y a GUARD_RESPALDO = 250 iteraciones o más del anterior. A GUARD_SEGUIDOS
# = 25 rechazos seguidos (un tramo sano llega a 18), `rebobina` vuelve ahí y sigue con lotes nuevos.
# `it` y el calendario no retroceden: `rebobina` restaura Adam pero conserva el lr vigente, porque
# el `state_dict` del optimizador trae el lr del respaldo y deshacía un halving cruzado. Y restaura
# una COPIA: `opt.load_state_dict` adopta los tensores que recibe, así que sin ella los pasos
# siguientes mutaban el respaldo y el segundo rebobinado al mismo dejaba a Adam como estaba.
# `--guard-amp` prueba amp = ‖p_0‖/‖p_S‖, p_s = ∂L/∂x_s (no la clave `amp` de MODES); sana, ~0.70.
# Viene apagada: alarga el backward hasta x_0, y en los eventos medidos ‖g‖ dispara igual o antes.

---------------------------------------------------------------------------------------------------

# --- MODOS DE EJECUCIÓN ----------------------------------------------------------------------
# Misma receta; cambian precisión, velocidad y reproducibilidad. Cada entrada de MODES fija:
#   amp            dtype de autocast: bf16 (7 bits de mantisa) en `rapido`, None en los otros dos.
#   tf32           convoluciones y matmuls en TF32 (10 bits) en `intermedio`; si no, fp32 IEEE.
#   deterministic  kernels deterministas, sin sumas atómicas cuyo orden varía entre corridas.
#   benchmark      cuDNN cronometra y elige el algoritmo de convolución: dos corridas idénticas
#                  pueden elegir distinto y separarse desde la iteración 1–2.
# Sólo `referencia`, fp32 IEEE de 23 bits, apaga `benchmark` y repite bit a bit; es también el
# único modo donde `--checkpointing` (recomputar el forward en el backward) es exacto.

---------------------------------------------------------------------------------------------------

# --- DATASET ---------------------------------------------------------------------------------
# Por defecto, BSDS400 en color: `train` + `test` de BSDS500, 400 imágenes; CBSD68 vive en `val`
# y no se entrena con ella. Otro dataset entra como `<raíz>/images/<split>/`, con un cargador por
# extensión en `ddr.data.IMAGE_LOADERS`. `--channels 1` cambia sólo K1: 387 970 → 387 394
# parámetros, los 32x2x3x3 = 576 pesos de los canales que sobran.
# El ruido, de desviación sigma/255 sobre datos en [0, 1], se sortea y se suma en CPU con su propio
# generador (seed·100 + 1). Con --sigma-max > 0 se sortean primero los sigmas por parche.

---------------------------------------------------------------------------------------------------

# --- OPTIMIZADOR -----------------------------------------------------------------------------
# Adam con un solo grupo y LR = 4e-4 para todo, como en el paper; el lr se divide por 2 en cada
# hito. El primero es `--lr-halve-start` (0 lo pone en `--lr-halve-every`), los demás van cada
# `--lr-halve-every`, y `--lr-halvings` les pone tope. Con 10⁵ iteraciones son 25k/50k/75k/100k,
# el StepLR del paper; con las 10 000 del default (ITERACIONES_TANDA), ninguno. Adelantarlos sirve
# porque el final rinde poco: a lr fijo, el tramo 76k→100k compra +0.0047 dB en 9 h de GPU. Entre
# dos hitos conviene dejar varias veces la memoria de Adam, 1/(1−β₂) = 1000 iteraciones.

---------------------------------------------------------------------------------------------------

# --- EVALUACIÓN Y ARCHIVOS DE SALIDA ---------------------------------------------------------
# Cada `--eval-every` iteraciones y en la última, `evaluate_denoising` mide la PSNR media sobre
# `--eval-list` (las 68 de CBSD68) con ruido de semilla fija por imagen, igual en toda evaluación.
# Se evalúa donde se entrena: el sigma del ruido y el de referencia, cuyo cociente reescalaría la
# entrada, valen los dos `--sigma`. En `--out` quedan:
#   config.json    las banderas, defaults incluidos. Se escribe al arrancar.
#   history.json   una entrada por evaluación: iteration, psnr, T, lambda.
#   traza.npy      float64, una fila por iteración y diez columnas (abajo). Se reescribe en cada
#                  evaluación: una corrida cortada pierde lo posterior a la última.
#   last.pth       la última evaluación; best.pth, la de mejor PSNR.
#   resume.pth     estado completo opt-in; --resume recupera el protocolo y la siguiente iteracion.
#                  Claves: config (la de `vnet_config`), model, iteration, psnr, optimizer.
#   estado.json    sólo al terminar: terminada, iteraciones_pedidas, iteraciones_hechas,
#                  mejor_psnr, psnr_final, rechazos, max_seguidos, rebobinados, horas, vram_pico_gb.
# Columnas de traza.npy, las cinco primeras anotadas antes del paso de Adam (2 y 4 tras el clip):
#   0 loss   1 T   2 ∂L/∂T   3 λ   4 ∂L/∂λ   5 ‖g‖ sin recortar   6 mediana de la ventana
#   7 amp (NaN sin `--guard-amp`)   8 rechazado (0/1)   9 rebobinado (0/1)
# El log de cada `--log-every` lleva loss, lr, T, λ, ‖g‖, max‖g‖ desde la línea anterior, rechazos,
# rebobinados, horas restantes y corr = ‖x_S − z‖/‖z − y‖: lo que corrigió la red, en unidades del
# ruido, sobre el último micro-lote (~1 es sano).
'''
