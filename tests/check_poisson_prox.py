"""Comprobaciones CPU del selector proximal; sin datasets ni CUDA."""

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ddr.model import PoissonDenoiseDataterm, VNet2D
from evaluate import load_vnet
from train import vnet_config


def main():
    torch.set_num_threads(1)
    stable = PoissonDenoiseDataterm()
    literal = PoissonDenoiseDataterm({"prox_variant": "literal_v1"})
    v = torch.tensor([-2., -.1, .2, 2.], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([.1, 1., .3, .8], dtype=torch.float64, requires_grad=True)
    tau = torch.tensor(.1, dtype=torch.float64, requires_grad=True)
    a, b = stable.prox(v, z, tau), literal.prox(v, z, tau)
    assert torch.allclose(a, b, atol=1e-14, rtol=1e-12)
    for ga, gb in zip(torch.autograd.grad(a.sum(), (v, z, tau)),
                      torch.autograd.grad(b.sum(), (v, z, tau))):
        assert torch.allclose(ga, gb, atol=1e-13, rtol=1e-11)
    # En b=0,z=0 la raiz literal tiene derivada singular; stable fija un convenio.
    edge = torch.tensor(.1, requires_grad=True)
    result = literal.prox(edge, torch.tensor(0.), torch.tensor(.1))
    assert result.item() == 0
    assert not torch.isfinite(torch.autograd.grad(result, edge)[0])
    edge = torch.tensor(.1, requires_grad=True)
    assert torch.isfinite(torch.autograd.grad(stable.prox(edge, torch.tensor(0.), torch.tensor(.1)), edge)[0])
    config = vnet_config(.1, dataterm="poisson", steps=2)
    old = VNet2D(config)
    config["D"]["config"]["prox_variant"] = "literal_v1"
    new = VNet2D(config)
    new.load_state_dict(old.state_dict(), strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pth"
        torch.save(dict(config=config, model=new.state_dict()), path)
        loaded, _ = load_vnet(path)
        assert loaded.D.prox_variant == "literal_v1"
    print("OK: valores y gradientes interiores, borde singular literal, checkpoint y state_dict compatibles")


if __name__ == "__main__":
    main()
