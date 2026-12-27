from __future__ import annotations

import time

from preprocessing import skeleton_filters
from preprocessing.keypoint_fill import keypoint_fill
from preprocessing.nms import nms, single_frame_nms
from preprocessing.tracking import (
    assign_tids_by_order,
    ntu_track_selection,
    pose_track,
    select_by_confidence,
    select_by_confidence_frame,
    select_by_order,
    select_by_order_frame,
    select_by_size,
    select_by_size_frame,
    select_tracks_by_motion,
)
from procedures.config import GeneralConfig, PreprocessConfig
from shared import FrameData, SkeletonData
from shared.skeletons import ntu_coco


def preprocess_per_frame(frame: FrameData, gcfg: GeneralConfig) -> FrameData:
    cfg = gcfg.prep_config
    if cfg.transform_to_combined:
        frame, _ = ntu_coco.from_frame(frame, gcfg.skeleton_type)
    if cfg.use_box_conf:
        skeleton_filters.remove_bodies_by_box_confidence_frame(frame, cfg.box_conf_threshold)
    if cfg.use_max_pose_conf:
        skeleton_filters.remove_by_max_possible_pose_confidence_frame(frame, cfg.max_pose_conf_threshold)
    if cfg.use_nms:
        single_frame_nms(frame)
    if cfg.use_size_selection:
        select_by_size_frame(frame, cfg.max_body_count)
    elif cfg.use_confidence_selection:
        select_by_confidence_frame(frame, cfg.max_body_count)
    elif cfg.use_order_selection:
        select_by_order_frame(frame, cfg.max_body_count)
    return frame


def preprocess_data_rest(data: SkeletonData, cfg: PreprocessConfig) -> SkeletonData:
    if cfg.use_tracking:
        pose_track(
            data.frames,
            threshold=cfg.pose_tracking_threshold,
            width_ratio=cfg.pose_tracking_width_ratio,
            height_ratio=cfg.pose_tracking_height_ratio,
        )
        if cfg.use_motion_selection:
            select_tracks_by_motion(data, cfg.max_body_count)
    else:
        assign_tids_by_order(data)
    keypoint_fill(data, cfg.keypoint_fill_type)
    return data


def _preprocess_data_ap_impl(
    data: SkeletonData,
    cfg: PreprocessConfig,
) -> tuple[SkeletonData, list[float]]:
    t0 = time.perf_counter()
    if cfg.transform_to_combined:
        data = ntu_coco.from_skeleton_data(data)
    t1 = time.perf_counter()

    if cfg.use_box_conf:
        skeleton_filters.remove_bodies_by_box_confidence(
            data, cfg.box_conf_threshold, cfg.box_conf_max_total, cfg.box_conf_max_frames
        )
    if cfg.use_max_pose_conf:
        skeleton_filters.remove_by_max_possible_pose_confidence(data, cfg.max_pose_conf_threshold)
    t2 = time.perf_counter()

    if cfg.use_nms:
        nms(data)
    t3 = time.perf_counter()

    if cfg.use_size_selection:
        select_by_size(data, cfg.max_body_count)
    elif cfg.use_confidence_selection:
        select_by_confidence(data, cfg.max_body_count)
    elif cfg.use_order_selection:
        select_by_order(data, cfg.max_body_count)

    if cfg.use_tracking:
        pose_track(
            data.frames,
            threshold=cfg.pose_tracking_threshold,
            width_ratio=cfg.pose_tracking_width_ratio,
            height_ratio=cfg.pose_tracking_height_ratio,
        )
        if cfg.use_motion_selection:
            select_tracks_by_motion(data, cfg.max_body_count)
    else:
        assign_tids_by_order(data)
    t4 = time.perf_counter()

    keypoint_fill(data, cfg.keypoint_fill_type)
    t5 = time.perf_counter()

    return data, [t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4]


def preprocess_data_ap(data: SkeletonData, cfg: PreprocessConfig) -> SkeletonData:
    data, _ = _preprocess_data_ap_impl(data, cfg)
    return data


def preprocess_data_ap_timed(data: SkeletonData, cfg: PreprocessConfig) -> tuple[SkeletonData, list[float]]:
    return _preprocess_data_ap_impl(data, cfg)


def preprocess_data_ntu(data: SkeletonData, cfg: PreprocessConfig) -> SkeletonData:
    if data.no_bodies():
        return data

    # Swap 3D points before ntu_coco conversion so poseXY and poseConf stay aligned in joint count
    if cfg.use_3d_points:
        for frame in data.frames:
            for body in frame.bodies:
                if body.poseXYZ is not None:
                    body.poseXY = body.poseXYZ

    if cfg.transform_to_combined:
        data = ntu_coco.from_skeleton_data(data)

    ntu_track_selection(data, cfg.max_body_count)
    keypoint_fill(data, cfg.keypoint_fill_type)
    return data

