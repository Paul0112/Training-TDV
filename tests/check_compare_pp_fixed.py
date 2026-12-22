"""Smoke test CPU del barrido multicheckpoint y montaje de dos filas."""

import csv
import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import vnet_config
from ddr.model import VNet2D


def main():
    variable = "--variable" in sys.argv
    mixed = "--mixed" in sys.argv
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        directory = root / "images/val"
        directory.mkdir(parents=True)
        pixels = np.random.default_rng(42).integers(20, 220, (16, 16, 3), dtype=np.uint8)
        names = [f"sample{i}" for i in range(68)]
        for name in names:
            Image.fromarray(pixels).save(directory / f"{name}.png")
        (root / "cbsd68.txt").write_text("\n".join(names))
        image = directory / "sample0.png"
        checkpoints = []
        for iteration in (10000, 20000, 30000):
            method = ("anscombe", "pp", "pl2")[len(checkpoints)] if mixed else "pp"
            config = vnet_config(.1, dataterm="poisson" if method == "pp" else "denoise", steps=2)
            if (variable or mixed) and method == "pp":
                config["D"]["config"].update(peak_scaling="relative", peak_reference=50.)
            config["R"]["config"].update(num_features=4, num_scales=1, num_mb=1)
            model = VNet2D(config)
            path = root / f"{iteration}.pth"
            torch.save(dict(model=model.state_dict(), config=config, iteration=iteration), path)
            checkpoints.append(path)
        digests = [hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints]
        sys.argv = ["compare", "--checkpoints", *map(str, checkpoints), "--data", str(root),
                    "--castle-image", str(image), "--crop", "0", "0", "8", "8",
                    "--peaks", "10", "50", "--device", "cpu", "--output", str(root / "out")]
        if variable:
            sys.argv.append("--variable")
        if mixed:
            sys.argv += ["--methods", "anscombe", "pp", "pl2", "--labels", "G-L2 + Anscombe", "P-P uniforme", "P-L2 uniforme"]
        runpy.run_path(str(ROOT / "scripts/benchmark/compare_pp_fixed.py"), run_name="__main__")
        rows = list(csv.DictReader((root / "out/summary.csv").open()))
        assert len(rows) == 6
        assert len({r["model"] for r in rows}) == 3
        for row in rows:
            scale = float(row["peak"])/50 if not mixed or row["model"] == "P-P uniforme" else 1.
            assert np.isclose(float(row["lambda_eval"]), float(row["lambda_checkpoint"]) * scale)
        assert (root / "out/comparison_peaks.png").is_file()
        crop = root / "out/water_castle/peak_30"
        assert len(list(crop.glob("*_crop.png"))) == 8
        assert len(json.loads((root / "out/protocol.json").read_text())["models"]) == 3
        assert digests == [hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints]
        if mixed:
            sys.argv = ['residuals','--comparison',str(root/'out'),'--image',str(image),'--device','cpu']
            runpy.run_path(str(ROOT/'scripts/benchmark/export_castle_residuals.py'),run_name='__main__')
            residuals = crop/'residuals'
            assert (residuals/'z_minus_x_crop.png').is_file()
            assert (residuals/'y_minus_x_crop.png').is_file()
            with np.load(residuals/'residuals_float32.npz') as values:
                for index in (1,2,3):
                    assert np.array_equal(values[f'z_minus_x_{index}'],values['z']-values[f'x_{index}'])
                    assert np.array_equal(values[f'y_minus_x_{index}'],values['y']-values[f'x_{index}'])
        print("OK: 3 modelos, 2 peaks, lambda sin acumulacion, PNG/CSV/JSON, crops de dos filas, checkpoints intactos")


if __name__ == "__main__":
    main()
