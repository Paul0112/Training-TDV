"""Autofuncion conocida y exportacion con checkpoint TDV pequeño, en CPU."""
import json
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import vnet_config
from ddr.model import VNet2D

torch.set_num_threads(1)
ns = runpy.run_path(str(ROOT / 'scripts/diagnostics/eigenfunctions.py'))
x = torch.ones(1, 1, 8, 8)
y, value = ns['calcular_autofuncion'](SimpleNamespace(R=SimpleNamespace(grad=lambda x: 3*x, energy=lambda x: 1.5*x.square())), x, 2)
assert torch.equal(x, y) and value == 3
diagonal = torch.tensor([1., 100.])
r = SimpleNamespace(grad=lambda x: diagonal*x, energy=lambda x: .5*diagonal*x.square())
initial = torch.tensor([1., 1.])
history = []
final, _ = ns['calcular_autofuncion'](SimpleNamespace(R=r), initial, 10, lr=1., history=history)
assert r.energy(final).sum() < r.energy(initial).sum()
assert abs(final.norm().item()-initial.norm().item()) < 1e-5
assert len(history) == 11
assert all(b['energy'] <= a['energy'] + 1e-6 for a,b in zip(history, history[1:]))
calls = iter(range(100))
bad = SimpleNamespace(grad=lambda x: diagonal*x, energy=lambda x: torch.tensor(float(next(calls))))
stopped = []
saved, _ = ns['calcular_autofuncion'](SimpleNamespace(R=bad), initial, 2, history=stopped)
assert torch.equal(saved, initial)
assert stopped[-1]['stop_reason'] == 'backtracking_exhausted'
assert stopped[-1]['iteration'] == 0
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    config = vnet_config(.1, steps=2)
    config['R']['config'].update(num_features=4, num_scales=1, num_mb=1)
    model = VNet2D(config)
    torch.save(dict(config=config, model=model.state_dict()), root/'model.pth')
    Image.fromarray(np.full((16,16,3), 100, dtype=np.uint8)).save(root/'image.png')
    sys.argv = ['eigenfunctions', '--checkpoint', str(root/'model.pth'), '--image', str(root/'image.png'),
                '--iters', '2', '--device', 'cpu', '--dtype', 'float64', '--output', str(root/'out')]
    ns['main']()
    folder = root/'out/TDV_eigenfunctions'
    values = np.load(folder/'image_full.npy')
    report = json.loads((folder/'image_full.json').read_text())
    assert values.shape == (16,16,3) and np.isfinite(values).all()
    assert values.dtype == np.float64 and report['dtype'] == 'float64'
    assert abs(report['final_norm']/report['initial_norm'] - 1) < 1e-5
    assert (folder/'image_full.png').is_file()
    assert (folder/'image_full_history.csv').is_file()
print('OK: autofuncion conocida, norma conservada y exportacion TDV CPU')
