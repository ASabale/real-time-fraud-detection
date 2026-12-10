"""Small structured logging helpers for pipeline events."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict


def log_event(logger: logging.Logger, event: str, **fields: Any) -> None:
    """
    Emit a compact JSON event payload through standard logging.
    """
    payload: Dict[str, Any] = {"event": event, **fields}
    logger.info(json.dumps(payload, sort_keys=True, default=str))

