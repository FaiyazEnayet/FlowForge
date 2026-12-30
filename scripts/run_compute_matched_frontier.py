# SPDX-License-Identifier: Apache-2.0
"""Run the FlowForge compute-matched architecture frontier benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flowforge.frontier.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
