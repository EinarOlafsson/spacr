"""The one place the ``Progress: n/total`` line printed by the pipelines is parsed.

``spacr.utils.print_progress`` writes exactly this shape and it is the only
progress signal the pipelines emit. Qt-free, so the Job queue, the run
dashboard and the Qt bridge all read progress the same way.
"""
from __future__ import annotations

import re

__all__ = ["PROGRESS_RE"]

PROGRESS_RE = re.compile(r"\bProgress:\s*(\d+)\s*/\s*(\d+)")
