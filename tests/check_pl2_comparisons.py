"""CPU: P-L2/P-L2, P-L2/P-P variable y montajes de cuatro paneles."""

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
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images = root / "images/val"
        images.mkdir(parents=True)
        names = [f"sample{i}" for i in range(68)]
        pixels = np.random.default_rng(42).integers(20, 220, (16, 16, 3), dtype=np.uint8)
        for name in names:
            Image.fromarray(pixels).save(images / f"{name}.png")
        (root / "cbsd68.txt").write_text("\n".join(names))
        paths = []
        for index, dataterm in enumerate(("denoise", "denoise", "poisson")):
            config = vnet_config(.1, dataterm=dataterm, steps=2)
            config["R"]["config"].update(num_features=4, num_scales=1, num_mb=1)
            if dataterm == "poisson":
                config["D"]["config"].update(peak_scaling="relative", peak_reference=50.)
            model = VNet2D(config)
            path = root / f"model{index}.pth"
            torch.save(dict(config=config, model=model.state_dict(), iteration=10000), path)
            paths.append(path)
        for index, extra in enumerate((["--second-pl2"], [])):
            folder = root / ("pl2_pair" if index == 0 else "pl2_pp")
            sys.argv = ["compare", "--fixed", str(paths[0]), "--matched", str(paths[index+1]),
                        "--first-pl2", *extra, "--first-label", "P-L2 A", "--second-label", "Modelo B",
                        "--data", str(root), "--peaks", "10", "50", "--device", "cpu", "--output", str(folder)]
            runpy.run_path(str(ROOT / "scripts/benchmark/compare_poisson_peaks.py"), run_name="__main__")
            report = json.loads((folder / "peak_10.json").read_text())
            assert report["fixed"]["lambda_scale"] == "unchanged"
            assert report["matched"]["lambda_scale"] == ("unchanged" if index == 0 else "internal")
        sys.argv = ["export", "--image", str(images / "sample0.png"), "--measurements", str(root),
                    "--folders", "pl2_pair", "pl2_pp", "--crop", "0", "0", "8", "8", "--montage", "--device", "cpu"]
        runpy.run_path(str(ROOT / "scripts/benchmark/export_castle_images.py"), run_name="__main__")
        for folder in ("pl2_pair", "pl2_pp"):
            assert (root / folder / "water_castle/peak_30/comparison_crop.png").is_file()
        print("OK: ambas comparaciones, P-L2 sin escalado, P-P interno y crops de cuatro paneles")


if __name__ == "__main__":
    main()
