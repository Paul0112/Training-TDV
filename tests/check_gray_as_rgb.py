"""Comprueba en CPU que ambos protocolos reciben la misma observacion gris."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from evaluate import evaluate_denoising, load_vnet


class RecordInput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x, z, peak=None):
        self.inputs.append(x.clone())
        if x.shape[1] == 3:
            # Media de canales retorna la observacion, aunque las salidas difieran.
            x = x * x.new_tensor([0.5, 1, 1.5])[None, :, None, None]
        return x.unsqueeze(0)


torch.set_num_threads(1)
data = [(torch.linspace(.1, .9, 16*16).reshape(1, 16, 16), "test")]
for kind in ("gaussian", "poisson"):
    gray, rgb = RecordInput(), RecordInput()
    a = evaluate_denoising(gray, data, noise_type=kind, poisson_peak=30)
    b = evaluate_denoising(rgb, data, noise_type=kind, poisson_peak=30, gray_as_rgb=True)
    assert torch.equal(gray.inputs[0].repeat(1, 3, 1, 1), rgb.inputs[0])
    for key in ("psnr_noisy", "ssim_noisy", "psnr_denoised", "ssim_denoised"):
        assert np.isclose(a[key], b[key], rtol=0, atol=1e-5), (key, a[key], b[key])
    assert b["gray_as_rgb"] and b["seed"] == 1234

from train import vnet_config
from ddr.model import VNet2D
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temp:
    config = vnet_config(.01, channels=3, steps=2)
    config["R"]["config"].update(num_features=4, num_scales=1, num_mb=1)
    path = Path(temp) / "rgb.pth"
    torch.save(dict(config=config, model=VNet2D(config).state_dict()), path)
    model, _ = load_vnet(path)
for mode in ("none", "unbiased"):
    r = evaluate_denoising(model, data, noise_type="poisson" if mode != "none" else "gaussian",
                           poisson_peak=30, anscombe_mode=mode, gray_as_rgb=True)
    assert np.isfinite(r["psnr_denoised"]) and np.isfinite(r["ssim_denoised"])
print("OK: ruido identico, promedio de salida, metricas grises y checkpoint RGB sintético (directo/Anscombe)")
