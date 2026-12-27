from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from shared.structs import Body, FrameData, SkeletonData


def skeleton_distance(skeleton1: np.ndarray, skeleton2: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(skeleton1 - skeleton2, axis=1)))


def skeleton_bbox(skeleton: np.ndarray) -> tuple[float, float, float, float]:
    min_x, max_x = float(np.min(skeleton[..., 0])), float(np.max(skeleton[..., 0]))
    min_y, max_y = float(np.min(skeleton[..., 1])), float(np.max(skeleton[..., 1]))
    return min_x, max_x, min_y, max_y


def body_bbox(body: Body) -> tuple[float, float, float, float]:
    return skeleton_bbox(body.poseXY)


def skeleton_middle(skeleton: np.ndarray) -> np.ndarray:
    min_x, max_x, min_y, max_y = skeleton_bbox(skeleton)
    return np.array([(min_x + max_x) * 0.5, (min_y + max_y) * 0.5], dtype=np.float32)


def calculate_movement_to_body_ratio(skeleton1: np.ndarray, skeleton2: np.ndarray, frames: int) -> np.ndarray:
    if frames <= 0:
        return np.zeros(2, dtype=np.float32)
    min_x1, max_x1, min_y1, max_y1 = skeleton_bbox(skeleton1)
    min_x2, max_x2, min_y2, max_y2 = skeleton_bbox(skeleton2)
    w = max_x1 - min_x1
    h = max_y1 - min_y1
    mid1 = np.array([(min_x1 + max_x1) * 0.5, (min_y1 + max_y1) * 0.5], dtype=np.float32)
    mid2 = np.array([(min_x2 + max_x2) * 0.5, (min_y2 + max_y2) * 0.5], dtype=np.float32)
    dist_per_frame = np.abs(mid2 - mid1) / frames
    denom = np.array([w if w > 1e-8 else np.inf, h if h > 1e-8 else np.inf], dtype=np.float32)
    return dist_per_frame / denom


def pose_track(
    frames: list[FrameData],
    threshold: int = 60,
    width_ratio: float = 100.0,
    height_ratio: float = 50.0,
) -> None:
    tracks: list[list[tuple[int, np.ndarray, int]]] = []
    active_indices: list[int] = []
    max_ratios = np.array([width_ratio, height_ratio], dtype=np.float32)

    for frame_index, frame in enumerate(frames):
        if not frame.bodies:
            continue
        poses = [b.poseXY for b in frame.bodies]
        m = len(poses)

        # Keep only tracks active within the threshold window
        active_indices = [idx for idx in active_indices if tracks[idx][-1][0] > frame_index - threshold]
        n = len(active_indices)

        matched_cols: set[int] = set()
        if n > 0:
            track_last = np.stack([tracks[idx][-1][1] for idx in active_indices], axis=0)  # (N, V, C)
            poses_arr = np.stack(poses, axis=0)  # (M, V, C)
            # Vectorized pairwise L2 distance summed across joints: (N, M)
            diff = track_last[:, np.newaxis, :, :] - poses_arr[np.newaxis, :, :, :]
            scores = np.linalg.norm(diff, axis=-1).sum(axis=-1)
            row, col = linear_sum_assignment(scores)

            for r, c in zip(row, col):
                t_idx = active_indices[r]
                last_frame_idx, last_pose, _ = tracks[t_idx][-1]
                move_ratios = calculate_movement_to_body_ratio(last_pose, poses[c], frame_index - last_frame_idx)
                if (move_ratios > max_ratios).any():
                    # Deny assignment: pose c will start a new track below
                    continue
                tracks[t_idx].append((frame_index, poses[c], int(c)))
                matched_cols.add(int(c))

        # Start new tracks for unmatched or denied poses
        for j in range(m):
            if j not in matched_cols:
                new_idx = len(tracks)
                tracks.append([(frame_index, poses[j], j)])
                active_indices.append(new_idx)

    # Assign tracking IDs to bodies
    for tid, track in enumerate(tracks):
        for frame_index, _, pos in track:
            frames[frame_index].bodies[pos].tid = tid


def get_valid_bodies(bodies: list[Body], ratio: float = 0.8) -> list[Body]:
    good_bodies = []
    for body in bodies:
        xs = body.poseXY[:, 0]
        ys = body.poseXY[:, 1]
        dy = ys.max() - ys.min()
        if dy > 0 and (xs.max() - xs.min()) / dy <= ratio:
            good_bodies.append(body)
    return good_bodies


def _group_bodies_by_tid(data: SkeletonData) -> dict[int, list[Body]]:
    grouped: dict[int, list[Body]] = defaultdict(list)
    for frame in data.frames:
        for body in frame.bodies:
            if body.tid is not None:
                grouped[body.tid].append(body)
    return grouped


def _track_motion_score(bodies: list[Body], good_bodies: list[Body]) -> float:
    all_var = float(np.sum(np.var(np.vstack([b.poseXY for b in bodies]), axis=0)))
    if not good_bodies:
        return all_var
    good_var = float(np.sum(np.var(np.vstack([b.poseXY for b in good_bodies]), axis=0)))
    return min(all_var, good_var)


def select_tracks_by_motion(data: SkeletonData, max_bodies: int = 2) -> list[int]:
    grouped = _group_bodies_by_tid(data)
    if not grouped:
        return []

    motions: dict[int, float] = {}
    backup_motions: dict[int, float] = {}
    for tid, bodies in grouped.items():
        good_bodies = get_valid_bodies(bodies)
        score = _track_motion_score(bodies, good_bodies)
        backup_motions[tid] = score
        if len(good_bodies) > 5 and len(good_bodies) / len(bodies) >= 0.3:
            motions[tid] = score

    if not motions:
        motions = backup_motions

    selected_tids = sorted(motions.keys(), key=lambda track_id: -motions[track_id])[:max_bodies]
    tid_mapping = {tid: i for i, tid in enumerate(selected_tids)}

    for frame in data.frames:
        kept = [body for body in frame.bodies if body.tid in tid_mapping]
        kept.sort(key=lambda b: tid_mapping[b.tid])
        for body in kept:
            body.tid = tid_mapping[body.tid]
        frame.bodies = kept

    return selected_tids


def ntu_track_selection(
    data: SkeletonData,
    max_bodies: int = 2,
    length_threshold: int = 11,
) -> list[int] | None:
    grouped = _group_bodies_by_tid(data)
    if len(grouped) <= 1:
        return None

    # Remove short sequences
    for tid, bodies in list(grouped.items()):
        if len(bodies) < length_threshold:
            data.remove_bodies_for_tid(tid)
            del grouped[tid]
    if len(grouped) <= 1:
        return None

    # Spread denoising
    min_valid_ratio = 1.0 - 0.69754
    good_motions: dict[int, float] = {}
    for tid, bodies in list(grouped.items()):
        good_bodies = get_valid_bodies(bodies, 0.8)
        if len(good_bodies) / len(bodies) > min_valid_ratio:
            good_motions[tid] = _track_motion_score(bodies, good_bodies)
        else:
            data.remove_bodies_for_tid(tid)

    if not good_motions:
        return []

    good_tids = sorted(good_motions.keys(), key=lambda x: -good_motions[x])
    tid_mapping = {tid: i for i, tid in enumerate(good_tids)}
    for frame in data.frames:
        for body in frame.bodies:
            if body.tid in tid_mapping:
                body.tid = tid_mapping[body.tid]
    if len(good_tids) <= 1:
        return [tid_mapping[x] for x in good_tids]

    # Combine non-overlapping tracks into at most max_bodies tracks (priority by motion)
    remapped_tids = [tid_mapping[x] for x in good_tids]
    tid_starts: dict[int, int] = {}
    tid_ends: dict[int, int] = {}
    for frame in data.frames:
        seq = frame.seqId
        for body in frame.bodies:
            tid = body.tid
            if tid not in tid_starts:
                tid_starts[tid] = seq
                tid_ends[tid] = seq
            else:
                if seq < tid_starts[tid]:
                    tid_starts[tid] = seq
                if seq > tid_ends[tid]:
                    tid_ends[tid] = seq

    tracks: list[list[int]] = [[remapped_tids[0]]] + [[] for _ in range(max_bodies - 1)]
    track_bounds: list[tuple[int, int] | None] = [
        (tid_starts[remapped_tids[0]], tid_ends[remapped_tids[0]])
    ] + [None for _ in range(max_bodies - 1)]

    for tid in remapped_tids[1:]:
        s, e = tid_starts[tid], tid_ends[tid]
        for ti in range(max_bodies):
            bounds = track_bounds[ti]
            if bounds is None:
                tracks[ti].append(tid)
                track_bounds[ti] = (s, e)
                break
            st, et = bounds
            # Non-overlapping intervals satisfy strict inequality max(st, s) > min(et, e)
            if max(st, s) > min(et, e):
                tracks[ti].append(tid)
                track_bounds[ti] = (min(s, st), max(e, et))
                break

    mapping: dict[int, int] = {}
    for track_id, tids_in_track in enumerate(tracks):
        for tid in tids_in_track:
            mapping[tid] = track_id

    for frame in data.frames:
        kept = [body for body in frame.bodies if body.tid in mapping]
        for body in kept:
            body.tid = mapping[body.tid]
        frame.bodies = kept

    return remapped_tids


def select_by_size(data: SkeletonData, max_bodies: int = 2) -> None:
    for frame in data.frames:
        select_by_size_frame(frame, max_bodies)


def select_by_size_frame(frame: FrameData, max_bodies: int = 2) -> None:
    if len(frame.bodies) <= max_bodies:
        return
    sizes = [
        (i, (bb[1] - bb[0]) * (bb[3] - bb[2]))
        for i, body in enumerate(frame.bodies)
        for bb in (body_bbox(body),)
    ]
    sizes.sort(key=lambda x: x[1], reverse=True)
    kept_indices = {idx for idx, _ in sizes[:max_bodies]}
    frame.bodies = [body for i, body in enumerate(frame.bodies) if i in kept_indices]


def select_by_confidence(data: SkeletonData, max_bodies: int = 2) -> None:
    for frame in data.frames:
        select_by_confidence_frame(frame, max_bodies)


def select_by_confidence_frame(frame: FrameData, max_bodies: int = 2) -> None:
    if len(frame.bodies) <= max_bodies:
        return
    confidences = [(i, float(np.sum(body.poseConf))) for i, body in enumerate(frame.bodies)]
    confidences.sort(key=lambda x: x[1], reverse=True)
    kept_indices = {idx for idx, _ in confidences[:max_bodies]}
    frame.bodies = [body for i, body in enumerate(frame.bodies) if i in kept_indices]


def select_by_order(data: SkeletonData, max_bodies: int = 2) -> None:
    for frame in data.frames:
        select_by_order_frame(frame, max_bodies)


def select_by_order_frame(frame: FrameData, max_bodies: int = 2) -> None:
    frame.bodies = frame.bodies[:max_bodies]


def assign_tids_by_order(data: SkeletonData) -> None:
    for frame in data.frames:
        for i, body in enumerate(frame.bodies):
            body.tid = i

