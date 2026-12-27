from __future__ import annotations

from shared.structs import FrameData, SkeletonData


def remove_by_max_pose_confidence(data: SkeletonData, threshold: float = 0.3) -> None:
    max_conf = max(
        (float(b.poseConf.sum()) for frame in data.frames for b in frame.bodies),
        default=0.0,
    )
    min_conf = max_conf * threshold
    for frame in data.frames:
        if frame.bodies:
            frame.bodies = [b for b in frame.bodies if b.poseConf.sum() >= min_conf]


def remove_by_max_possible_pose_confidence_frame(frame: FrameData, threshold: float = 0.3) -> None:
    if not frame.bodies:
        return
    min_conf = frame.bodies[0].poseXY.shape[0] * threshold
    frame.bodies = [b for b in frame.bodies if b.poseConf.sum() >= min_conf]


def remove_by_max_possible_pose_confidence(data: SkeletonData, threshold: float = 0.3) -> None:
    for frame in data.frames:
        remove_by_max_possible_pose_confidence_frame(frame, threshold)


def remove_bodies_by_box_confidence(
    data: SkeletonData,
    threshold: float = 0.5,
    max_total: float = 1.0,
    max_frames: float = 1.0,
) -> bool:
    """Remove bodies with box confidence below threshold, unless removal exceeds allowed ratios.

    :param data: SkeletonData to filter in-place
    :param threshold: minimum box confidence to retain a body
    :param max_total: maximum fraction of total bodies allowed to be removed
    :param max_frames: maximum fraction of non-empty frames allowed to become completely empty
    :return: True if filtering was applied, False if aborted due to ratio guards
    """
    total_count = 0
    removed_count = 0
    frames_with_bodies = 0
    frames_with_all_bodies_removed = 0
    filtered_per_frame: list[list] = []

    for frame in data.frames:
        bodies = frame.bodies
        if not bodies:
            filtered_per_frame.append(bodies)
            continue
        frames_with_bodies += 1
        total_count += len(bodies)
        kept = [b for b in bodies if b.boxConf is None or b.boxConf.sum() >= threshold]
        removed = len(bodies) - len(kept)
        removed_count += removed
        if not kept:
            frames_with_all_bodies_removed += 1
        filtered_per_frame.append(kept)

    if total_count == 0:
        return True
    if removed_count > max_total * total_count:
        return False
    if frames_with_all_bodies_removed > max_frames * frames_with_bodies:
        return False

    for frame, kept in zip(data.frames, filtered_per_frame):
        frame.bodies = kept
    return True


def remove_bodies_by_box_confidence_frame(frame: FrameData, threshold: float = 0.5) -> None:
    """Remove bodies with box confidence below threshold from a single frame."""
    if frame.bodies:
        frame.bodies = [b for b in frame.bodies if b.boxConf is None or b.boxConf.sum() >= threshold]

