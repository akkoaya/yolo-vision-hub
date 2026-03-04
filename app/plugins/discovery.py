from __future__ import annotations

import logging

from app.plugins.registry import PluginRegistry


logger = logging.getLogger(__name__)


def discover_plugins() -> None:
    """
    Best-effort plugin discovery/registration.

    Note: some plugins also self-register on module import, but the registry may
    be empty if those modules were never imported in the current process.
    """

    registry = PluginRegistry()

    try:
        from app.plugins.ultralytics_plugin import UltralyticsPlugin

        try:
            registry.register(UltralyticsPlugin())
        except ValueError:
            # Already registered
            pass
    except Exception as e:
        logger.warning("Failed to discover Ultralytics plugin: %s", e)

