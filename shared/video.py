"""Lightweight video frame iteration utilities."""
from __future__ import annotations

from typing import Iterator

import cv2
import numpy as np


def every_nth_frame(video_capture: cv2.VideoCapture, n: int) -> Iterator[tuple[bool, np.ndarray | None]]:
    """Yield every n-th frame from an OpenCV VideoCapture without decoding skipped frames."""
    if n <= 0:
        raise ValueError(f"Frame interval n must be positive, got {n}")
    frame_number = 0
    while video_capture.isOpened():
        grabbed = video_capture.grab()
        if not grabbed:
            yield False, None
            break
        if frame_number % n == 0:
            ok, frame = video_capture.retrieve()
            if not ok:
                yield False, None
                break
            yield True, frame
        frame_number += 1
