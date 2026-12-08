"""Distributed rank helpers shared by the launcher and loggers."""

import os


def get_machine_local_and_dist_rank() -> tuple[int, int]:
    """Read torchrun ranks; a direct single-process launch uses rank zero."""
    return int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("RANK", 0))
