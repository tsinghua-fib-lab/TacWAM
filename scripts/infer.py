"""Predict an action/tactile chunk from an observation tensor dictionary."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hydra
from tacwam.runtime import run_inference


@hydra.main(config_path="../configs", config_name="infer", version_base="1.3")
def main(cfg):
    run_inference(cfg)


if __name__ == "__main__":
    main()
