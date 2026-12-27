from __future__ import annotations

import numpy as np

from shared.structs import Body, FrameData, SkeletonData

"""
Parametric Pose NMS adapted from the AlphaPose repository.
"""

mu = 1.7
delta1 = 1.0
delta2 = 2.65
gamma = 22.48
matchThreds = 5
scoreThreds = 0.3
alpha = 0.1


def get_parametric_distance(
    i: int,
    all_preds: np.ndarray,
    keypoint_scores: np.ndarray,
    ref_dist: float,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    if dist is None:
        dist = np.linalg.norm(all_preds[i : i + 1] - all_preds, axis=2)

    mask = dist <= ref_dist
    scores = np.atleast_2d(np.squeeze(keypoint_scores))
    pred_scores = scores[i : i + 1]  # (1, V) broadcasts over (N, V)

    score_dists = np.where(
        mask,
        np.tanh(pred_scores / delta1) * np.tanh(scores / delta1),
        0.0,
    )
    point_dist = np.exp(-dist / delta2)
    return np.sum(score_dists, axis=1) + mu * np.sum(point_dist, axis=1)


def pose_merge_fast(
    ref_pose: np.ndarray,
    cluster_preds: np.ndarray,
    cluster_scores: np.ndarray,
    ref_dist: float,
) -> tuple[np.ndarray, np.ndarray]:
    if cluster_preds.ndim == 2:
        cluster_preds = cluster_preds[np.newaxis, ...]
        cluster_scores = cluster_scores[np.newaxis, ...]

    dist = np.linalg.norm(ref_pose[np.newaxis, ...] - cluster_preds, axis=2)
    clamped_ref = min(ref_dist, 15.0)
    mask = dist <= clamped_ref

    masked_scores = cluster_scores * mask[..., np.newaxis]
    score_sum = np.sum(masked_scores, axis=0, keepdims=True)
    normed_scores = np.divide(
        masked_scores,
        score_sum,
        out=np.zeros_like(masked_scores),
        where=score_sum > 0,
    )

    final_pose = np.sum(cluster_preds * normed_scores, axis=0)
    final_score = np.sum(masked_scores * normed_scores, axis=0)
    return final_pose, final_score


def pck_match(
    pick_pred: np.ndarray,
    all_preds: np.ndarray,
    ref_dist: float,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    if dist is None:
        dist = np.linalg.norm(pick_pred[np.newaxis, ...] - all_preds, axis=2)
    clamped_ref = min(ref_dist, 7.0)
    return np.sum(dist <= clamped_ref, axis=1)


def pose_nms_body(
    bboxes: np.ndarray,
    bbox_scores: np.ndarray,
    bbox_ids: np.ndarray | list,
    pose_preds: np.ndarray,
    pose_scores: np.ndarray,
    areaThres: float = 0.0,
):
    """Parametric Pose NMS algorithm.

    bboxes:      (N, 4)
    bbox_scores: (N, 1)
    pose_preds:  (N, V, 2)
    pose_scores: (N, V)
    """
    n_samples = bboxes.shape[0]
    if n_samples == 0:
        return [], [], [], [], []

    ori_pose_scores_2d = np.where(pose_scores == 0, 1e-5, pose_scores)
    ori_pose_scores_3d = ori_pose_scores_2d[..., np.newaxis]

    widths = bboxes[:, 2] - bboxes[:, 0]
    heights = bboxes[:, 3] - bboxes[:, 1]
    ref_dists = alpha * np.maximum(widths, heights)

    human_scores = ori_pose_scores_2d.mean(axis=1)
    active_ids = np.arange(n_samples, dtype=np.intp)

    pick: list[int] = []
    merge_ids: list[np.ndarray] = []

    while active_ids.size > 0:
        cur_scores = human_scores[active_ids]
        pick_local = int(np.argmax(cur_scores))
        pick_global = int(active_ids[pick_local])
        pick.append(pick_global)

        cur_preds = pose_preds[active_ids]
        cur_kp_scores = ori_pose_scores_2d[active_ids]
        ref_dist = float(ref_dists[pick_global])

        # Compute pairwise keypoint distance once for both parametric distance and PCK match
        dist = np.linalg.norm(cur_preds[pick_local : pick_local + 1] - cur_preds, axis=2)
        simi = get_parametric_distance(pick_local, cur_preds, cur_kp_scores, ref_dist, dist=dist)
        num_match_keypoints = pck_match(cur_preds[pick_local], cur_preds, ref_dist, dist=dist)

        delete_mask = (simi > gamma) | (num_match_keypoints >= matchThreds)
        delete_mask[pick_local] = True

        merge_ids.append(active_ids[delete_mask])
        active_ids = active_ids[~delete_mask]

    res_bboxes = []
    res_bbox_scores = []
    res_pose_preds = []
    res_pose_scores = []
    res_pick_ids = []

    for j, pick_global in enumerate(pick):
        if float(np.max(ori_pose_scores_2d[pick_global])) < scoreThreds:
            continue

        merge_id = merge_ids[j]
        if merge_id.size == 1:
            merge_pose = pose_preds[pick_global]
            merge_score = ori_pose_scores_3d[pick_global]
        else:
            merge_pose, merge_score = pose_merge_fast(
                pose_preds[pick_global],
                pose_preds[merge_id],
                ori_pose_scores_3d[merge_id],
                float(ref_dists[pick_global]),
            )

        if float(np.max(merge_score)) < scoreThreds:
            continue

        if areaThres > 0:
            xmax = float(merge_pose[:, 0].max())
            xmin = float(merge_pose[:, 0].min())
            ymax = float(merge_pose[:, 1].max())
            ymin = float(merge_pose[:, 1].min())
            if 2.25 * (xmax - xmin) * (ymax - ymin) < areaThres:
                continue

        res_bboxes.append(bboxes[pick_global])
        res_bbox_scores.append(bbox_scores[pick_global])
        res_pose_preds.append(merge_pose)
        res_pose_scores.append(merge_score)
        res_pick_ids.append(pick_global)

    return res_bboxes, res_bbox_scores, res_pose_preds, res_pose_scores, res_pick_ids


def single_frame_nms(frame: FrameData) -> None:
    if not frame.bodies:
        return
    if any(b.box is None or b.boxConf is None for b in frame.bodies):
        return

    boxes = np.stack([x.box for x in frame.bodies], axis=0)
    box_confs = np.stack([x.boxConf for x in frame.bodies], axis=0)
    pose_xys = np.stack([x.poseXY for x in frame.bodies], axis=0)
    pose_confs = np.stack([x.poseConf for x in frame.bodies], axis=0).reshape(len(frame.bodies), -1)

    new_boxes, new_box_confs, new_pose_xys, new_pose_confs, pick_ids = pose_nms_body(
        boxes, box_confs, [], pose_xys, pose_confs, 0.0
    )

    frame.bodies = [
        Body(
            poseXY=new_pose_xys[i],
            poseConf=new_pose_confs[i],
            box=new_boxes[i],
            boxConf=new_box_confs[i],
            poseXYZ=frame.bodies[pick_ids[i]].poseXYZ,
            tid=frame.bodies[pick_ids[i]].tid,
        )
        for i in range(len(new_boxes))
    ]


def nms(data: SkeletonData) -> None:
    for frame in data.frames:
        single_frame_nms(frame)

