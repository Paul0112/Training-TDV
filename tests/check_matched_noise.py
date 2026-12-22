"""Comprobaciones CPU del ensayo emparejado; no entrena ni requiere datasets."""

import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from ddr.matched_noise import sample_peaks, add_matched_noise
from ddr.model import VNet2D
from train import vnet_config
from evaluate import evaluate_denoising
from ddr.poisson_methods import denoise_anscombe


torch.set_num_threads(1)
clean = torch.full((4, 3, 128, 128), 0.4)
pg = [torch.Generator().manual_seed(2) for _ in range(2)]
ng = [torch.Generator().manual_seed(1) for _ in range(2)]
for _ in range(3):
    levels = [sample_peaks(4, 5, 100, g, "cpu") for g in pg]
    assert torch.equal(*levels)
    assert ((levels[0] >= 5) & (levels[0] <= 100)).all()
    for kind, peaks, gen in zip(("poisson", "gaussian"), levels, ng):
        observed, sigma = add_matched_noise(clean, peaks, kind, gen)
        expected = clean.mean((1, 2, 3)) / peaks.flatten()
        actual = (observed - clean).square().mean((1, 2, 3))
        assert torch.allclose(actual, expected, rtol=0.04)
        assert torch.allclose((sigma.flatten() / 255)**2, expected)

cfg = vnet_config(0.1, dataterm="poisson", steps=2)
legacy = VNet2D(cfg)
cfg2 = copy.deepcopy(cfg)
cfg2["D"]["config"].update(peak_scaling="relative", peak_reference=50)
variable = VNet2D(cfg2)
variable.load_state_dict(legacy.state_dict(), strict=True)
z = torch.full((2, 3, 16, 16), 0.4)
# Igualdad exacta a referencia y con los checkpoints antiguos, sin tocar pesos.
with torch.no_grad():
    assert torch.equal(legacy(z, z), legacy(z, z, peak=5))
    assert torch.equal(legacy(z, z), variable(z, z, peak=50))
peaks = torch.tensor([5., 100.]).reshape(2, 1, 1, 1)
batch = variable(z, z, peak=peaks)
for i in range(2):
    assert torch.allclose(batch[:, i:i+1], variable(z[i:i+1], z[i:i+1], peak=peaks[i]), atol=1e-6)
batch[-1].square().sum().backward()
assert torch.isfinite(variable.lmbda.grad) and variable.lmbda.grad.abs() > 0
try:
    variable(z, z)
except ValueError:
    pass
else:
    raise AssertionError("Un checkpoint variable debe exigir peak")

gc = vnet_config(0.1, steps=2)
gc["noise_training"] = dict(protocol="matched_mse_v1", noise_type="gaussian")
gaussian = VNet2D(gc)
data = [(z[0], "test")]
r1 = evaluate_denoising(gaussian, data, sigma=15, sigma_ref=25)
r2 = evaluate_denoising(gaussian, data, sigma=15, sigma_ref=99)
assert r1["psnr_denoised"] == r2["psnr_denoised"]
a1 = denoise_anscombe(z[0].permute(1, 2, 0).numpy(), 30, gaussian, sigma_ref=25)
a2 = denoise_anscombe(z[0].permute(1, 2, 0).numpy(), 30, gaussian, sigma_ref=99)
assert (a1 == a2).all()
print("OK: niveles pareados, MSE, fidelidad por parche, gradientes, legacy y gaussiano ciego/Anscombe")

# Ejercita el bucle real con dos parches pequenos, sin compilacion ni workers.
import json
import tempfile
from PIL import Image
import train

with tempfile.TemporaryDirectory(prefix="tdv-matched-test-") as tmp:
    root = Path(tmp)
    for split in ("train", "val"):
        folder = root / "images" / split
        folder.mkdir(parents=True)
        Image.new("RGB", (16, 16), (100, 120, 140)).save(folder / "sample.png")
    (root / "eval.txt").write_text("sample\n")
    train.BATCH_SIZE, train.PATCH_SIZE = 2, 16
    original_loader = train.DataLoader
    original_compile = torch.compile
    def cpu_loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        kwargs.pop("prefetch_factor", None)
        return original_loader(*args, **kwargs)
    train.DataLoader = cpu_loader
    torch.compile = lambda fn, **kwargs: fn
    try:
        # Este script se ejecuta con CUDA_VISIBLE_DEVICES vacio.
        assert not torch.cuda.is_available(), "Ejecutar con CUDA_VISIBLE_DEVICES vacio"
        for kind, dataterm, variation in [("poisson", "poisson", False), ("gaussian", "denoise", False),
                                           ("poisson", "poisson", True), ("gaussian", "denoise", True),
                                           ("poisson", "denoise", True)]:
            out = root / (kind + ("_uniform" if variation else "") + ("_pl2" if kind == "poisson" and dataterm == "denoise" else ""))
            sys.argv = ["train.py", "--out", str(out), "--iterations", "1", "--steps", "2",
                        "--micro-batch", "1", "--mode", "referencia", "--data-root", str(root),
                        "--train-splits", "train", "--eval-list", str(root / "eval.txt"),
                        "--eval-every", "1", "--matched-peak-noise", "--poisson-peak", "50",
                        "--poisson-peak-min", "5", "--poisson-peak-max", "100",
                        "--noise-type", kind, "--dataterm", dataterm]
            if variation:
                start = sys.argv.index("--matched-peak-noise")
                end = sys.argv.index("--noise-type")
                sys.argv[start:end] = ["--variation", "--distribution", "uniform", "--noise-range", "5", "100", "--poisson-peak", "50"]
            train.main()
            ck = torch.load(out / "last.pth", map_location="cpu", weights_only=False)
            expected = "variable_sigma_v1" if variation and kind == "gaussian" else "matched_mse_v1"
            assert ck["config"]["noise_training"]["protocol"] == expected
            assert ck["config"]["noise_training"]["distribution"] == ("uniform" if variation else "loguniform")
            if kind == "poisson" and dataterm == "denoise":
                assert ck["config"]["D"]["type"] == "denoise"
                assert ck["config"]["D"]["config"].get("peak_scaling", "none") == "none"
        pp = json.loads((root / "poisson_uniform/diagnostico.jsonl").read_text())
        pl2 = json.loads((root / "poisson_uniform_pl2/diagnostico.jsonl").read_text())
        assert [m["peaks"] for m in pp["micros"]] == [m["peaks"] for m in pl2["micros"]]
        assert [m["noisy"] for m in pp["micros"]] == [m["noisy"] for m in pl2["micros"]]
        reports = [json.loads((root / kind / "diagnostico.jsonl").read_text()) for kind in ("poisson", "gaussian")]
        assert [m["peaks"] for m in reports[0]["micros"]] == [m["peaks"] for m in reports[1]["micros"]]
    finally:
        train.DataLoader = original_loader
        torch.compile = original_compile
print("OK: bucle train, validacion y guardado de ambos brazos; mismos peaks")
