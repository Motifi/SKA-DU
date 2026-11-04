"""Device selection.

Moved verbatim from ``Communication_System/attachment.py``.
"""

from __future__ import annotations

import torch


def device_select():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")
