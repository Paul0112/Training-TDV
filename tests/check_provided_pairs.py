"""Comprueba que evaluar pares no vuelve a generar ruido."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from unittest.mock import patch
from evaluate import evaluate_denoising


class Identity(torch.nn.Module):
    def forward(self, x, z, peak=None):
        return [z]


clean = torch.full((3, 16, 16), 0.5)
noisy = clean + 0.1
with patch('evaluate.add_noise', side_effect=AssertionError('Ruido añadido')):
    result = evaluate_denoising(Identity(), [(clean, 'a')],
                               noisy_dataset=[(noisy, 'a')])
assert abs(result['psnr_noisy'] - 20) < 1e-4
assert result['psnr_noisy'] == result['psnr_denoised']
assert result['noise_source'] == 'provided_pairs'
try:
    evaluate_denoising(Identity(), [(clean, 'a')], noisy_dataset=[(noisy, 'b')])
except ValueError:
    pass
else:
    raise AssertionError('Se aceptó un par incorrecto')
print('OK: pares existentes sin ruido añadido; métricas y nombres verificados')
