"""Entry point for the QKD-secured federated IDS pipeline.

Usage:
    python main.py --config config.yaml
"""
from __future__ import annotations

import argparse

from src.config import load_config
from src.pipeline import Pipeline
from src.utils.logger import get_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantum-secured federated intrusion detection for 6G-IoT."
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Path to the YAML config file."
    )
    args = parser.parse_args()

    logger = get_logger()
    cfg = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    Pipeline(cfg, logger).run()
    logger.info("Done. Artifacts written to: %s", cfg.output_dir)


if __name__ == "__main__":
    main()
