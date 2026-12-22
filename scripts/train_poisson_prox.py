"""Entrenamiento P-P con proximal stable o literal, sin modificar train.py.

Ejecutar desde Training-TDV. Las demas opciones se pasan a train.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--poisson-prox", choices=["stable", "literal"], default="stable")
    args, remaining = parser.parse_known_args()
    original_config = train.vnet_config

    def config_with_prox(*positional, **kwargs):
        config = original_config(*positional, **kwargs)
        if config["D"]["type"] != "poisson":
            raise ValueError("Este lanzador requiere --dataterm poisson")
        config["D"]["config"]["prox_variant"] = {
            "stable": "stable_exact_v1", "literal": "literal_v1"}[args.poisson_prox]
        return config

    train.vnet_config = config_with_prox
    sys.argv = [sys.argv[0], *remaining]
    print(f"Proximal Poisson: {args.poisson_prox}", flush=True)
    try:
        train.main()
    finally:
        train.vnet_config = original_config


if __name__ == "__main__":
    main()
