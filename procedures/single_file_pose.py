from __future__ import annotations

import os
from argparse import Namespace
from typing import Optional

import torch
from tqdm import tqdm

from pose_estimation import DetectionLoader, init_detector, init_pose_model, read_ap_configs, run_pose_worker
from procedures.config import GeneralConfig
from shared.dataset_info import DatasetInfo
from shared.helpers import calculate_interval
from shared.structs import FrameData, SkeletonData
from shared.visualize_skeleton_file import visualize


def single_file_pose(
    filename: str,
    cfg: GeneralConfig,
    save_video: Optional[str] = None,
    save_skeleton: Optional[str] = None,
) -> SkeletonData:
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Video file not found: {filename!r}")
    pose_cfg = cfg.pose_config

    device = torch.device(cfg.device)
    ap_cfg, det_cfg, opts = read_ap_configs(
        cfg.skeleton_type,
        device,
        pose_cfg.detector_cfg,
        pose_cfg.detector_weights,
        pose_cfg.estimation_cfg,
        pose_cfg.estimation_weights,
    )

    detector = init_detector(opts, det_cfg)
    detector.load_model()
    pose_model = init_pose_model(device, ap_cfg, ap_cfg.weights_file)

    frame_interval = calculate_interval(cfg.window_length, cfg.samples_per_window)
    det_loader = DetectionLoader(
        filename,
        detector,
        ap_cfg,
        opts,
        "video",
        pose_cfg.detector_batch_size,
        pose_cfg.detector_queue_size,
        frame_interval,
    )
    det_threads = det_loader.start()
    pose_data_queue, pose_thread = run_pose_worker(
        pose_model, det_loader, opts, pose_cfg.estimation_batch_size, pose_cfg.estimation_queue_size
    )

    frames: list[FrameData] = []
    try:
        for i in tqdm(range(det_loader.datalen), dynamic_ncols=True):
            data = pose_data_queue.get()
            if data is None:
                break
            frames.append(FrameData(i, len(data), data))
    finally:
        det_loader.terminate()
        for t in (*det_threads, pose_thread):
            if t is not None and t.is_alive():
                t.join(timeout=5.0)

    data = SkeletonData(
        "estimated",
        cfg.skeleton_type,
        DatasetInfo(),
        filename,
        det_loader.datalen,
        frames,
        len(frames),
        det_loader.frameSize,
        frame_interval,
    )
    visualize(
        data,
        data.video_file,
        wait_key=1000 // 30,
        draw_bbox=True,
        draw_confidences=False,
        draw_frame_number=False,
        skip_frames=True,
        save_file=save_video or None,
    )
    if save_skeleton:
        data.save(save_skeleton)
    return data


def handle_pose_estimation(args: Namespace) -> bool:
    if not os.path.isfile(args.video_file):
        print(f"{args.video_file} does not exist")
        return False
    if args.save_video and not os.path.isdir(os.path.dirname(args.save_video) or "."):
        print(f"Folder for {args.save_video} does not exist")
        return False
    if args.save_skeleton and not os.path.isdir(os.path.dirname(args.save_skeleton) or "."):
        print(f"Folder for {args.save_skeleton} does not exist")
        return False
    cfg = GeneralConfig.from_yaml_file(args.config)
    single_file_pose(
        args.video_file,
        cfg,
        save_video=args.save_video or None,
        save_skeleton=args.save_skeleton or None,
    )
    return True

