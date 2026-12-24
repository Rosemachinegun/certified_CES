#!/usr/bin/env python3
"""双目显示界面：负责画面缩放、占位图和左右拼接。"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULT_PANEL_SIZE = (640, 360)


def blank_frame(size: tuple[int, int] = DEFAULT_PANEL_SIZE) -> np.ndarray:
    """生成无信号时使用的黑色占位图。"""

    width, height = size
    return np.zeros((height, width, 3), dtype=np.uint8)


def resize_frame(
    frame: np.ndarray,
    size: tuple[int, int] = DEFAULT_PANEL_SIZE,
) -> np.ndarray:
    """把单路相机画面缩放到 dashboard 面板尺寸。"""

    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def make_camera_dashboard(
    frames: list[np.ndarray | None],
    size: tuple[int, int] = DEFAULT_PANEL_SIZE,
) -> np.ndarray:
    """把多路相机画面横向拼接成一个 dashboard。"""

    images: list[np.ndarray] = []
    for frame in frames:
        image = blank_frame(size) if frame is None else resize_frame(frame, size)
        images.append(image)
    return np.hstack(images)
