"""Guardado atomico del estado completo al final de una iteracion 2D."""

import hashlib
import os
import random

import numpy as np
import torch


def rng_state(noise_gen, peak_gen):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                noise=noise_gen.get_state(), peak=peak_gen.get_state())


def restore_rng(state, noise_gen, peak_gen):
    """Restaurar despues de construir modelo, optimizador y el iterador de datos."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    noise_gen.set_state(state["noise"])
    peak_gen.set_state(state["peak"])


def dataset_fingerprint(dataset):
    """Incluye contenido y orden de imagenes, que determinan los parches por indice."""
    digest = hashlib.sha256()
    for image in dataset.images:
        digest.update(str((image.shape, image.dtype)).encode())
        digest.update(image.tobytes())
    return digest.hexdigest()


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
