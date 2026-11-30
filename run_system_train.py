import logging

import hydra
from omegaconf import DictConfig

from adversariallm.training.system_loop import run_system_training

log = logging.getLogger(__name__)


@hydra.main(config_path="./conf", config_name="system_train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    try:
        run_system_training(cfg)
    except Exception:
        log.exception("system-loss training run crashed")
        raise


if __name__ == "__main__":
    main()
