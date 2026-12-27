"""Unified SkeletonSpec dataclass and registry for all supported skeleton layouts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from shared.skeletons import coco, ntu, ntu_coco


@dataclass(frozen=True)
class SkeletonSpec:
    name: str
    num_nodes: int
    center: int | tuple[int, int]
    edges: tuple[tuple[int, int], ...]
    bones: tuple[tuple[int, int], ...]
    angles: tuple[tuple[int, int, int], ...]
    angles_to_zero: tuple[int, ...]
    parts: tuple[np.ndarray, ...]
    drawn_limbs: tuple[tuple[int, int], ...]
    prepare_draw_keypoints: Callable[[np.ndarray], np.ndarray]
    center_position_func: Callable[[np.ndarray], np.ndarray]
    spine_size_func: Callable[[np.ndarray], np.ndarray]
    alignment_keypoint_func: Callable[[np.ndarray], np.ndarray]


SKELETON_REGISTRY: dict[str, SkeletonSpec] = {
    "coco17": SkeletonSpec(
        name="coco17",
        num_nodes=coco.num_nodes,
        center=(5, 6),
        edges=tuple(coco.edges),
        bones=tuple(coco.bones),
        angles=tuple(coco.angles),
        angles_to_zero=tuple(coco.angles_to_zero),
        parts=tuple(coco.parts),
        drawn_limbs=tuple(coco.drawn_limbs),
        prepare_draw_keypoints=coco.prepare_draw_keypoints,
        center_position_func=coco.center_position_func,
        spine_size_func=coco.spine_size,
        alignment_keypoint_func=coco.alignment_keypoint_value,
    ),
    "ntu": SkeletonSpec(
        name="ntu",
        num_nodes=ntu.num_nodes,
        center=ntu.center,
        edges=tuple(ntu.edges),
        bones=tuple(ntu.bones),
        angles=tuple(ntu.angles),
        angles_to_zero=tuple(ntu.angles_to_zero),
        parts=tuple(ntu.parts),
        drawn_limbs=tuple(ntu.drawn_limbs),
        prepare_draw_keypoints=ntu.prepare_draw_keypoints,
        center_position_func=ntu.center_position_func,
        spine_size_func=ntu.spine_size,
        alignment_keypoint_func=ntu.alignment_keypoint_value,
    ),
    "ntu_coco": SkeletonSpec(
        name="ntu_coco",
        num_nodes=ntu_coco.num_nodes,
        center=ntu_coco.center,
        edges=tuple(ntu_coco.edges),
        bones=tuple(ntu_coco.bones),
        angles=tuple(ntu_coco.angles),
        angles_to_zero=tuple(ntu_coco.angles_to_zero),
        parts=tuple(ntu_coco.parts),
        drawn_limbs=tuple(ntu_coco.drawn_limbs),
        prepare_draw_keypoints=ntu_coco.prepare_draw_keypoints,
        center_position_func=ntu_coco.center_position_func,
        spine_size_func=ntu_coco.spine_size,
        alignment_keypoint_func=ntu_coco.alignment_keypoint_value,
    ),
}


def get_skeleton(name: str) -> SkeletonSpec:
    spec = SKELETON_REGISTRY.get(name)
    if spec is None:
        raise ValueError(f"Unknown skeleton layout: {name!r}. Available: {sorted(SKELETON_REGISTRY)}")
    return spec
