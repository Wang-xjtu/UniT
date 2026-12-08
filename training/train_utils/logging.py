# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

"""Console and per-run file logging for distributed workers."""

import logging
from pathlib import Path
import sys


def setup_logging(name: str, output_dir: str | None = None, rank: int = 0,
                  log_level_primary: str = "INFO", log_level_secondary: str = "WARNING",
                  all_ranks: bool = False) -> None:
    logger = logging.getLogger()
    logger.setLevel(log_level_primary)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter("%(levelname)s %(asctime)s %(filename)s:%(lineno)d: %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(log_level_primary if rank == 0 else log_level_secondary)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if output_dir is not None and (rank == 0 or all_ranks):
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        filename = "log.txt" if rank == 0 else f"log_{rank}.txt"
        file_handler = logging.FileHandler(directory / filename)
        file_handler.setLevel(log_level_primary)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
