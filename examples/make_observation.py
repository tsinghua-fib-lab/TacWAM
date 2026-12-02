"""Write a synthetic observation dictionary for inference."""

import argparse
from pathlib import Path
import torch


def make_observation():
    return {
        "input_image": torch.zeros(3, 224, 448),
        "z_ctrl_history": torch.zeros(32, 128),
        "proprio": torch.zeros(7),
        "prompt": "Grasp the object.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/observation.pt"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(make_observation(), args.output)
    print(f"Wrote synthetic observation to {args.output}")
