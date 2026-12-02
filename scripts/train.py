"""Entry point for the two TacWAM training stages."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import hydra
from tacwam.runtime import run_training


@hydra.main(config_path="../configs", config_name="train_saf", version_base="1.3")
def main(cfg):
    run_training(cfg)


if __name__ == "__main__":
    main()
