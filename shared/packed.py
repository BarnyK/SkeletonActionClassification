"""Flat CSR-packed skeleton representation for high-throughput preprocessing and I/O."""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from typing import Optional

import numpy as np

from shared.dataset_info import DatasetInfo
from shared.structs import Body, FrameData, SkeletonData


@dataclass
class PackedSkeleton:
    """Contiguous array representation of a multi-frame skeleton sequence.

    Bodies in frame `t` occupy indices `frame_offsets[t] : frame_offsets[t + 1]`.
    """

    frame_offsets: np.ndarray  # int32 (T + 1,)
    frame_seq_ids: np.ndarray  # int32 (T,)
    pose_xy: np.ndarray  # float32 (N, V, C)
    pose_conf: np.ndarray  # float32 (N, V)
    boxes: Optional[np.ndarray]  # float32 (N, 4) or None
    box_conf: Optional[np.ndarray]  # float32 (N,) or None
    tids: np.ndarray  # int32 (N,), -1 when unassigned
    source: str
    skeleton_type: str
    dataset_info: Optional[DatasetInfo]
    video_file: str
    original_image_shape: Optional[tuple[int, int]]
    frame_interval: int = 1

    @property
    def num_frames(self) -> int:
        return int(self.frame_seq_ids.shape[0])

    @property
    def num_bodies(self) -> int:
        return int(self.pose_xy.shape[0])

    @property
    def num_joints(self) -> int:
        return int(self.pose_xy.shape[1]) if self.pose_xy.ndim >= 2 else 0

    @property
    def num_coords(self) -> int:
        return int(self.pose_xy.shape[2]) if self.pose_xy.ndim >= 3 else 0

    def filter_mask(self, keep_mask: np.ndarray) -> PackedSkeleton:
        """Return a new PackedSkeleton keeping only bodies where keep_mask is True."""
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.all():
            return self
        t_count = self.num_frames
        new_offsets = np.empty(t_count + 1, dtype=np.int32)
        new_offsets[0] = 0
        if self.num_bodies > 0:
            prefix = np.concatenate(([0], np.cumsum(keep_mask, dtype=np.int32)))
            new_offsets[1:] = prefix[self.frame_offsets[1:]]
        else:
            new_offsets[1:] = 0

        return PackedSkeleton(
            frame_offsets=new_offsets,
            frame_seq_ids=self.frame_seq_ids,
            pose_xy=np.ascontiguousarray(self.pose_xy[keep_mask], dtype=np.float32),
            pose_conf=np.ascontiguousarray(self.pose_conf[keep_mask], dtype=np.float32),
            boxes=np.ascontiguousarray(self.boxes[keep_mask], dtype=np.float32) if self.boxes is not None else None,
            box_conf=np.ascontiguousarray(self.box_conf[keep_mask], dtype=np.float32) if self.box_conf is not None else None,
            tids=np.ascontiguousarray(self.tids[keep_mask], dtype=np.int32),
            source=self.source,
            skeleton_type=self.skeleton_type,
            dataset_info=self.dataset_info,
            video_file=self.video_file,
            original_image_shape=self.original_image_shape,
            frame_interval=self.frame_interval,
        )

    @classmethod
    def from_raw_dict(cls, data: dict) -> PackedSkeleton:
        """Pack directly from a raw SkeletonData pickle dict without constructing FrameData/Body dataclasses."""
        frames = data["frames"]
        t_count = len(frames)
        offsets = np.empty(t_count + 1, dtype=np.int32)
        seq_ids = np.empty(t_count, dtype=np.int32)
        offsets[0] = 0

        total_bodies = 0
        for i, fr in enumerate(frames):
            seq_ids[i] = fr["seqId"] if isinstance(fr, dict) else fr.seqId
            bodies = fr["bodies"] if isinstance(fr, dict) else fr.bodies
            total_bodies += len(bodies)
            offsets[i + 1] = total_bodies

        di_raw = data.get("dataset_info")
        if isinstance(di_raw, dict):
            dataset_info = DatasetInfo(**di_raw)
        elif isinstance(di_raw, DatasetInfo):
            dataset_info = di_raw
        else:
            dataset_info = None

        if total_bodies == 0:
            return cls(
                frame_offsets=offsets,
                frame_seq_ids=seq_ids,
                pose_xy=np.empty((0, 0, 2), dtype=np.float32),
                pose_conf=np.empty((0, 0), dtype=np.float32),
                boxes=None,
                box_conf=None,
                tids=np.empty((0,), dtype=np.int32),
                source=data.get("source", ""),
                skeleton_type=data.get("type", "coco17"),
                dataset_info=dataset_info,
                video_file=data.get("video_file", ""),
                original_image_shape=data.get("original_image_shape"),
                frame_interval=data.get("frame_interval", 1),
            )

        # Find first body to determine shapes
        first_body = None
        for fr in frames:
            bodies = fr["bodies"] if isinstance(fr, dict) else fr.bodies
            if bodies:
                first_body = bodies[0]
                break

        is_dict = isinstance(first_body, dict)
        first_xy = first_body["poseXY"] if is_dict else first_body.poseXY
        v_count, c_dim = first_xy.shape
        has_box = (first_body.get("box") if is_dict else first_body.box) is not None
        has_box_conf = (first_body.get("boxConf") if is_dict else first_body.boxConf) is not None

        pose_xy = np.empty((total_bodies, v_count, c_dim), dtype=np.float32)
        pose_conf = np.empty((total_bodies, v_count), dtype=np.float32)
        boxes = np.empty((total_bodies, 4), dtype=np.float32) if has_box else None
        box_conf = np.empty((total_bodies,), dtype=np.float32) if has_box_conf else None
        tids = np.full((total_bodies,), -1, dtype=np.int32)

        idx = 0
        for fr in frames:
            bodies = fr["bodies"] if isinstance(fr, dict) else fr.bodies
            for b in bodies:
                if isinstance(b, dict):
                    pose_xy[idx] = b["poseXY"]
                    pose_conf[idx] = np.asarray(b["poseConf"]).reshape(-1)
                    if boxes is not None and b.get("box") is not None:
                        boxes[idx] = b["box"]
                    if box_conf is not None and b.get("boxConf") is not None:
                        box_conf[idx] = float(np.asarray(b["boxConf"]).sum())
                    if b.get("tid") is not None:
                        tids[idx] = int(b["tid"])
                else:
                    pose_xy[idx] = b.poseXY
                    pose_conf[idx] = np.asarray(b.poseConf).reshape(-1)
                    if boxes is not None and b.box is not None:
                        boxes[idx] = b.box
                    if box_conf is not None and b.boxConf is not None:
                        box_conf[idx] = float(np.asarray(b.boxConf).sum())
                    if b.tid is not None:
                        tids[idx] = int(b.tid)
                idx += 1

        return cls(
            frame_offsets=offsets,
            frame_seq_ids=seq_ids,
            pose_xy=pose_xy,
            pose_conf=pose_conf,
            boxes=boxes,
            box_conf=box_conf,
            tids=tids,
            source=data.get("source", ""),
            skeleton_type=data.get("type", "coco17"),
            dataset_info=dataset_info,
            video_file=data.get("video_file", ""),
            original_image_shape=data.get("original_image_shape"),
            frame_interval=data.get("frame_interval", 1),
        )

    @classmethod
    def from_skeleton_data(cls, data: SkeletonData) -> PackedSkeleton:
        return cls.from_raw_dict(
            {
                "frames": data.frames,
                "source": data.source,
                "type": data.type,
                "dataset_info": data.dataset_info,
                "video_file": data.video_file,
                "original_image_shape": data.original_image_shape,
                "frame_interval": data.frame_interval,
            }
        )

    @classmethod
    def load_pkl(cls, filename: str) -> PackedSkeleton:
        with open(filename, "rb") as f:
            raw = pickle.load(f)
        return cls.from_raw_dict(raw)

    def save_npz(self, filename: str) -> None:
        """Save in uncompressed .npz format for >100x faster loading than pickle."""
        meta = {
            "source": self.source,
            "skeleton_type": self.skeleton_type,
            "dataset_info": self.dataset_info.to_dict() if self.dataset_info is not None else None,
            "video_file": self.video_file,
            "original_image_shape": list(self.original_image_shape) if self.original_image_shape is not None else None,
            "frame_interval": self.frame_interval,
            "has_boxes": self.boxes is not None,
            "has_box_conf": self.box_conf is not None,
        }
        arrays: dict[str, np.ndarray] = {
            "frame_offsets": self.frame_offsets,
            "frame_seq_ids": self.frame_seq_ids,
            "pose_xy": self.pose_xy,
            "pose_conf": self.pose_conf,
            "tids": self.tids,
            "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        }
        if self.boxes is not None:
            arrays["boxes"] = self.boxes
        if self.box_conf is not None:
            arrays["box_conf"] = self.box_conf
        np.savez(filename, **arrays)

    @classmethod
    def load_npz(cls, filename: str) -> PackedSkeleton:
        with np.load(filename, allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["meta_json"]).decode("utf-8"))
            di_raw = meta.get("dataset_info")
            dataset_info = DatasetInfo(**di_raw) if isinstance(di_raw, dict) else None
            im_shape = tuple(meta["original_image_shape"]) if meta.get("original_image_shape") is not None else None
            return cls(
                frame_offsets=npz["frame_offsets"],
                frame_seq_ids=npz["frame_seq_ids"],
                pose_xy=npz["pose_xy"],
                pose_conf=npz["pose_conf"],
                boxes=npz["boxes"] if meta.get("has_boxes") else None,
                box_conf=npz["box_conf"] if meta.get("has_box_conf") else None,
                tids=npz["tids"],
                source=meta.get("source", ""),
                skeleton_type=meta.get("skeleton_type", "coco17"),
                dataset_info=dataset_info,
                video_file=meta.get("video_file", ""),
                original_image_shape=im_shape,
                frame_interval=int(meta.get("frame_interval", 1)),
            )

    @classmethod
    def load(cls, filename: str) -> PackedSkeleton:
        if filename.endswith(".npz"):
            return cls.load_npz(filename)
        return cls.load_pkl(filename)

    def to_skeleton_data(self) -> SkeletonData:
        frames: list[FrameData] = []
        for t in range(self.num_frames):
            s = int(self.frame_offsets[t])
            e = int(self.frame_offsets[t + 1])
            bodies = [
                Body(
                    poseXY=self.pose_xy[i],
                    poseConf=self.pose_conf[i][:, np.newaxis],
                    box=self.boxes[i] if self.boxes is not None else None,
                    boxConf=np.array([self.box_conf[i]], dtype=np.float32) if self.box_conf is not None else None,
                    poseXYZ=None,
                    tid=int(self.tids[i]) if self.tids[i] >= 0 else None,
                )
                for i in range(s, e)
            ]
            frames.append(FrameData(int(self.frame_seq_ids[t]), len(bodies), bodies))
        return SkeletonData(
            source=self.source,
            type=self.skeleton_type,
            dataset_info=self.dataset_info,
            video_file=self.video_file,
            length=self.num_frames,
            frames=frames,
            lengthB=self.num_frames,
            original_image_shape=self.original_image_shape,
            frame_interval=self.frame_interval,
        )
