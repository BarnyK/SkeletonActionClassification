from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from shared.dataset_info import DatasetInfo


@dataclass
class WindowProperties:
    length: int
    interlace: int
    step: int


@dataclass
class Body:
    poseXY: np.ndarray
    poseConf: np.ndarray
    box: Optional[np.ndarray] = None
    boxConf: Optional[np.ndarray] = None
    poseXYZ: Optional[np.ndarray] = None
    tid: Optional[int] = None

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class FrameData:
    seqId: int
    count: int
    bodies: List[Body]
    text: str = ""  #: used for visualization

    def __post_init__(self) -> None:
        converted: List[Body] = []
        for x in self.bodies:
            if isinstance(x, Body):
                converted.append(x)
            elif isinstance(x, dict):
                converted.append(Body(**x))
            else:
                raise TypeError(f"Expected Body or dict, got {type(x).__name__}")
        self.bodies = converted

    def to_dict(self) -> dict:
        return {
            "seqId": self.seqId,
            "count": self.count,
            "bodies": [x.to_dict() for x in self.bodies],
            "text": self.text,
        }


@dataclass
class SkeletonData:
    source: str
    type: str
    dataset_info: Optional[DatasetInfo]
    video_file: str
    length: int
    frames: List[FrameData]
    lengthB: Optional[int] = None
    original_image_shape: Optional[Tuple[int, int]] = None
    frame_interval: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.dataset_info, dict):
            self.dataset_info = DatasetInfo(**self.dataset_info)

        converted: List[FrameData] = []
        for x in self.frames:
            if isinstance(x, FrameData):
                converted.append(x)
            elif isinstance(x, dict):
                converted.append(FrameData(**x))
            else:
                raise TypeError(f"Expected FrameData or dict, got {type(x).__name__}")
        self.frames = converted

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "type": self.type,
            "dataset_info": self.dataset_info.to_dict() if self.dataset_info is not None else None,
            "video_file": self.video_file,
            "length": self.length,
            "frames": [fd.to_dict() for fd in self.frames],
            "lengthB": self.lengthB,
            "original_image_shape": self.original_image_shape,
            "frame_interval": self.frame_interval,
        }

    def save(self, filename: str) -> None:
        with open(filename, "wb") as f:
            pickle.dump(self.to_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(filename: str) -> SkeletonData:
        with open(filename, "rb") as f:
            data = pickle.load(f)
        return SkeletonData(**data)

    def get_all_tids(self) -> set[int]:
        return {body.tid for frame in self.frames for body in frame.bodies if body.tid is not None}

    def get_all_bodies_for_tid(self, tid: int) -> List[Body]:
        ret = []
        for frame in self.frames:
            for body in frame.bodies:
                if body.tid == tid:
                    ret.append(body)
                    break
        return ret

    def get_joints_count(self) -> int:
        return next((b.poseXY.shape[0] for f in self.frames for b in f.bodies), 0)

    def get_points_shape(self) -> tuple[int, ...]:
        shape = next((b.poseXY.shape for f in self.frames for b in f.bodies), None)
        if shape is None:
            raise ValueError("No bodies found")
        return shape

    def _to_matrix_attr(self, attr: str, channels: int) -> Optional[np.ndarray]:
        tids = sorted(self.get_all_tids())
        if not tids:
            return None
        tid_to_idx = {tid: i for i, tid in enumerate(tids)}
        m = len(tids)
        t = self.lengthB if self.lengthB is not None else len(self.frames)
        v = self.get_joints_count()

        mat = np.zeros((m, t, v, channels), dtype=np.float32)
        counts = [0] * m
        for frame in self.frames:
            for body in frame.bodies:
                idx = tid_to_idx.get(body.tid)
                if idx is not None:
                    pos = counts[idx]
                    if pos >= t:
                        raise ValueError(f"Too many bodies for tid:{body.tid} (expected {t})")
                    mat[idx, pos] = getattr(body, attr)
                    counts[idx] = pos + 1

        for tid, idx in tid_to_idx.items():
            if counts[idx] != t:
                raise ValueError(f"Missing bodies for tid:{tid} (got {counts[idx]}, expected {t})")
        return mat

    def to_matrix(self) -> Optional[np.ndarray]:
        tids = self.get_all_tids()
        if not tids:
            return None
        _, c = self.get_points_shape()
        return self._to_matrix_attr("poseXY", c)

    def no_bodies(self) -> bool:
        return not any(frame.bodies for frame in self.frames)

    def to_matrix_confidences(self) -> Optional[np.ndarray]:
        return self._to_matrix_attr("poseConf", 1)

    def get_frame_body(self, frame_id: int, body_tid: int) -> Optional[Body]:
        for body in self.frames[frame_id].bodies:
            if body.tid == body_tid:
                return body
        return None

    def remove_bodies_for_tid(self, tid: int) -> None:
        for frame in self.frames:
            frame.bodies = [body for body in frame.bodies if body.tid != tid]

    def get_all_bodies_for_tid_with_seq(self, tid: int) -> list[tuple[int, Body]]:
        """Get all bodies for given tid with their sequence numbers."""
        return [(frame.seqId, body) for frame in self.frames for body in frame.bodies if body.tid == tid]

