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

    try:
        from app.plugins.mmdet_plugin import MMDetPlugin

        try:
            registry.register(MMDetPlugin())
        except ValueError:
            pass
    except Exception as e:
        logger.warning("Failed to discover MMDet plugin: %s", e)

    try:
        from app.plugins.mmseg_plugin import MMSegPlugin

        try:
            registry.register(MMSegPlugin())
        except ValueError:
            pass
    except Exception as e:
        logger.warning("Failed to discover MMSeg plugin: %s", e)

    try:
        from app.plugins.paddleocr_plugin import PaddleOCRPlugin

        try:
            registry.register(PaddleOCRPlugin())
        except ValueError:
            pass
    except Exception as e:
        logger.warning("Failed to discover PaddleOCR plugin: %s", e)
