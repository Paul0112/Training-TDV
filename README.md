# Training-TDV para ruido Poisson e imágenes astronómicas

Este repositorio contiene el código para entrenar y evaluar modelos de **Total Deep Variation (TDV)** en imágenes 2D. Es un fork de [CIB-UC-QSM/Training-TDV](https://github.com/CIB-UC-QSM/Training-TDV), adaptado para los experimentos de [tdv-tuning](https://github.com/Paul0112/tdv-tuning).

El objetivo es estudiar cómo cambia la reconstrucción al pasar de ruido gaussiano a ruido Poisson. Para ello se comparan dos modelos entrenados con observaciones degradadas por ruido Poisson, uno con fidelidad cuadrática (P-L2) y otro con fidelidad Poisson (P-P). Como referencia se utiliza el modelo gaussiano de los autores con la transformada de Anscombe.

Los scripts permiten evaluar los modelos en imágenes naturales y astronómicas. En estas últimas también se mide, mediante fotometría de apertura, cuánto se conserva el flujo de las estrellas después de la reconstrucción.

Los checkpoints seleccionados, los notebooks, las figuras y el análisis de los resultados se encuentran en **[Paul0112/tdv-tuning](https://github.com/Paul0112/tdv-tuning)**.

## Estructura principal

- [`train.py`](train.py) y [`evaluate.py`](evaluate.py) permiten entrenar modelos y evaluar checkpoints con PSNR y SSIM.
- [`ddr/`](ddr/) contiene el modelo TDV, los términos de fidelidad, la generación de ruido y la transformada de Anscombe.
- [`scripts/benchmark/`](scripts/benchmark/) compara modelos para distintos niveles de ruido gaussiano y Poisson.
- [`scripts/astro/`](scripts/astro/) prepara recortes FITS y reconstruye imágenes astronómicas.
- [`scripts/photometry/`](scripts/photometry/) detecta estrellas y compara flujos y magnitudes.
- [`scripts/diagnostics/`](scripts/diagnostics/) permite examinar el entrenamiento, el número de pasos y las autofunciones del regularizador.
- [`tests/`](tests/) reúne las pruebas numéricas y de reproducibilidad.

## Uso local

Desde la raíz del repositorio, con [uv](https://docs.astral.sh/uv/) instalado, se pueden consultar las opciones de entrenamiento y evaluación.

```sh
uv sync
uv run python train.py --help
uv run python evaluate.py --help
```

Por defecto, el entrenamiento usa las imágenes de BSDS500 en `datasets/bsds500/images/train/` y `test/`. La validación usa las imágenes de `val/` incluidas en [`cbsd68.txt`](datasets/bsds500/cbsd68.txt). Las imágenes se descargan por separado.

Con los datos preparados, este ejemplo entrena un modelo P-P con un nivel de ruido fijo de *peak* 50 y guarda la corrida fuera del repositorio.

```sh
uv run python train.py --noise-type poisson --poisson-peak 50 --dataterm poisson --out ../tdv-results/runs/pp_peak50
```

Para entrenar P-L2 con el mismo ruido, cambia `--dataterm poisson` por `--dataterm denoise` y elige otra carpeta de salida.

Las rutas se configuran en [`tdv_paths.py`](tdv_paths.py) mediante `TDV_DATA`, `TDV_CHECKPOINTS` y `TDV_OUTPUT`. Si ya tienes una copia de [tdv-tuning](https://github.com/Paul0112/tdv-tuning), puedes apuntar `TDV_CHECKPOINTS` a su carpeta `checkpoints/` para reutilizar los pesos.

## Referencias

- [CIB-UC-QSM/Training-TDV](https://github.com/CIB-UC-QSM/Training-TDV), repositorio de entrenamiento del que deriva este fork.
- [VLOGroup/tdv](https://github.com/VLOGroup/tdv), implementación oficial de TDV.
- E. Kobler, A. Effland, K. Kunisch y T. Pock, [*Total Deep Variation for Linear Inverse Problems*](https://arxiv.org/abs/2001.05005), CVPR, 2020.

