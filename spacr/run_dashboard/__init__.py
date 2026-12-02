"""spaCR Run dashboard (alpha, off by default): a web page for a run in progress.

Everything the page does goes through the Job queue controller; there is no
second runner. See :func:`attach`.
"""
from __future__ import annotations

from typing import Any, Optional

__all__ = ["attach"]


def attach(controller: Any, settings: Any = None) -> Optional[Any]:
    """Give ``controller`` a dashboard when the alpha setting is on.

    :param controller: the :class:`spacr.qt.job_queue.JobQueueController`.
    :param settings: a :class:`spacr.run_dashboard.config.DashboardSettings`;
        read from the preferences when None.
    :returns: the manager, or None while ``dashboard/enabled`` is off.
    """
    from .config import load_settings

    settings = settings or load_settings()
    if not settings.enabled:
        return None
    from .manager import DashboardManager

    return DashboardManager(controller, settings)
