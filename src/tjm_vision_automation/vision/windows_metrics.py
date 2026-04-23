from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging

logger = logging.getLogger(__name__)

class ICONMETRICSW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("iHorzSpacing", ctypes.c_int),
        ("iVertSpacing", ctypes.c_int),
        ("iTitleWrap", ctypes.c_int),
        ("lfFont", ctypes.c_byte * 92), # LOGFONTW is 92 bytes
    ]

def get_desktop_icon_spacing() -> tuple[int, int]:
    """
    Returns the horizontal and vertical desktop icon spacing in pixels.
    Defaults to (75, 75) if the system call fails.
    """
    try:
        metrics = ICONMETRICSW()
        metrics.cbSize = ctypes.sizeof(ICONMETRICSW)
        # SPI_GETICONMETRICS = 0x002D
        result = ctypes.windll.user32.SystemParametersInfoW(0x002D, metrics.cbSize, ctypes.byref(metrics), 0)
        
        if result:
            horz = int(metrics.iHorzSpacing)
            vert = int(metrics.iVertSpacing)
            logger.debug("Desktop icon metrics retrieved: horz=%d, vert=%d", horz, vert)
            return (horz, vert)
        else:
            logger.warning("Failed to get icon metrics via SystemParametersInfoW. Falling back to (75, 75).")
    except Exception as exc:
        logger.warning("Error getting icon metrics: %s. Falling back to (75, 75).", exc)

    return (75, 75)
