"""CPU: 120 iteraciones con/sin guardado completo, y restauracion del estado."""

import copy
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from ddr.model import VNet2D
from ddr.training_state import restore_rng, rng_state, atomic_save


def main():
    assert not torch.cuda.is_available(), "Ejecutar con CUDA_VISIBLE_DEVICES vacio"
    torch.set_num_threads(1)
    original_loader, original_compile = train.DataLoader, torch.compile
    original_batch, original_patch = train.BATCH_SIZE, train.PATCH_SIZE
    original_config = train.vnet_config
    snapshots = {}

    def small_config(*args, **kwargs):
        config = original_config(*args, **kwargs)
        config["R"]["config"].update(num_features=4, num_scales=1, num_mb=1)
        return config

    def cpu_loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False)
        kwargs.pop("prefetch_factor", None)
        return original_loader(*args, **kwargs)

    def save(payload, path):
        snapshots[payload["iteration"]] = copy.deepcopy(payload)
        atomic_save(payload, path)

    train.BATCH_SIZE, train.PATCH_SIZE = 2, 16
    train.DataLoader, torch.compile = cpu_loader, lambda fn, **kwargs: fn
    train.vnet_config, train.atomic_save = small_config, save
    try:
        with tempfile.TemporaryDirectory(prefix="tdv-resume-test-") as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                directory = root / "images" / split
                directory.mkdir(parents=True)
                pixels = np.random.default_rng(42).integers(20, 220, (20, 20, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(directory / "sample.png")
            (root / "eval.txt").write_text("sample\n")
            for enabled in (False, True):
                out = root / str(enabled)
                sys.argv = ["train.py", "--out", str(out), "--iterations", "120",
                            "--schedule-iterations", "240", "--lr-halve-every", "60",
                            "--steps", "2", "--micro-batch", "1", "--mode", "referencia",
                            "--data-root", str(root), "--train-splits", "train",
                            "--eval-list", str(root / "eval.txt"), "--eval-every", "60", "--log-every", "60",
                            "--noise-type", "poisson", "--dataterm", "poisson", "--poisson-peak", "50",
                            "--variation", "--distribution", "uniform", "--noise-range", "5", "100"]
                if enabled:
                    sys.argv.append("--save-resume")
                train.main()
            traces = [np.load(root / name / "traza.npy") for name in ("False", "True")]
            # La columna de amplificacion desactivada contiene NaN en ambos brazos.
            assert np.array_equal(*traces, equal_nan=True)
            assert traces[0].tobytes() == traces[1].tobytes()
            checkpoints = [torch.load(root / name / "last.pth", weights_only=False) for name in ("False", "True")]
            for key in checkpoints[0]["model"]:
                assert torch.equal(checkpoints[0]["model"][key], checkpoints[1]["model"][key])
            state = torch.load(root / "True/resume.pth", weights_only=False)
            assert state["iteration"] == 120 and state["next_patch_index"] == 240
            assert state["metadata"]["schedule_iterations"] == 240
            assert set(state["scheduler"]["milestones"]) == {60, 120, 180, 240}
            assert state["guard"]["respaldo"] is not None
            assert state["best_psnr"] == max(row["psnr"] for row in state["history"])
            ng, pg = torch.Generator(), torch.Generator()
            restored = VNet2D(state["config"])
            restored.load_state_dict(state["model"])
            opt = torch.optim.Adam(restored.parameters(), lr=train.LR, betas=train.BETAS)
            sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[60, 120, 180, 240], gamma=.5)
            opt.load_state_dict(state["optimizer"])
            sched.load_state_dict(state["scheduler"])
            assert sched.last_epoch == 120
            assert opt.param_groups[0]["lr"] == state["optimizer"]["param_groups"][0]["lr"]
            for index, moments in opt.state_dict()["state"].items():
                for key, value in moments.items():
                    assert torch.equal(value, state["optimizer"]["state"][index][key])
            restore_rng(state["rng"], ng, pg)
            expected = (torch.rand(4, generator=ng), torch.rand(4, generator=pg), torch.rand(4), np.random.rand(), random.random())
            restore_rng(state["rng"], ng, pg)
            actual = (torch.rand(4, generator=ng), torch.rand(4, generator=pg), torch.rand(4), np.random.rand(), random.random())
            assert all(torch.equal(a, b) for a, b in zip(expected[:3], actual[:3]))
            assert expected[3:] == actual[3:]
            # Reproduce el ruido del primer microlote de la iteracion 61 desde el guardado de 60.
            mid = snapshots[60]
            restore_rng(mid["rng"], ng, pg)
            dataset = train.PatchDataset2D.from_root(root, ("train",), patch_size=16, channels=3,
                                                   length=240, seed=0)
            clean = dataset[mid["next_patch_index"]].unsqueeze(0)
            peak = train.sample_peaks(1, 5, 100, pg, "cpu", "uniform")
            noisy, _ = train.add_matched_noise(clean, peak, "poisson", ng)
            rows = [json.loads(line) for line in (root / "True/diagnostico.jsonl").read_text().splitlines()]
            assert rows[60]["micros"][0]["peaks"] == peak.flatten().tolist()
            assert rows[60]["micros"][0]["noisy"]["media"] == noisy.mean().item()
            print("OK: 120 iteraciones bit a bit con/sin guardado; restauracion Adam/scheduler/RNG; siguiente parche/peak/ruido; proteccion completa")
    finally:
        train.DataLoader, torch.compile = original_loader, original_compile
        train.BATCH_SIZE, train.PATCH_SIZE = original_batch, original_patch
        train.vnet_config, train.atomic_save = original_config, atomic_save


if __name__ == "__main__":
    main()
