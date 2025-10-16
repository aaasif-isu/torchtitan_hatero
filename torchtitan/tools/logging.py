# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import os
import sys

# --- NEW: Get the Local Rank (GPU Index) from the environment ---
# This variable is set by torchrun to 0, 1, 2, etc.
RANK_ID = os.environ.get("LOCAL_RANK", "0") # Default to 0 for non-distributed runs
# -----------------------------------------------------------------

logger = logging.getLogger()


def init_logger() -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)

    # --- MODIFIED LINE: Inject the Rank ID into the log format ---
    # The f-string is used to prefix the entire message with the rank.
    formatter = logging.Formatter(
        f"[titan] [RANK {RANK_ID}] %(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    # -------------------------------------------------------------


    # formatter = logging.Formatter(
    #     "[titan] %(asctime)s - %(name)s - %(levelname)s - %(message)s"
    # )
    
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # suppress verbose torch.profiler logging
    os.environ["KINETO_LOG_LEVEL"] = "5"


_logged: set[str] = set()


def warn_once(logger: logging.Logger, msg: str) -> None:
    """Log a warning message only once per unique message.

    Uses a global set to track messages that have already been logged
    to prevent duplicate warning messages from cluttering the output.

    Args:
        logger (logging.Logger): The logger instance to use for warning.
        msg (str): The warning message to log.
    """
    if msg not in _logged:
        logger.warning(msg)
        _logged.add(msg)
