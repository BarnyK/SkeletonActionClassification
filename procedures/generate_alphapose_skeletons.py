from __future__ import annotations

import os
from argparse import Namespace

import torch
from tqdm import tqdm

from pose_estimation.detection_loader import DetectionLoader
from pose_estimation.helpers import init_detector, init_pose_model, read_ap_configs
from pose_estimation.pose_worker import run_pose_worker
from procedures.config import GeneralConfig
from shared.dataset_info import name_info_func_map
from shared.helpers import folder_check
from shared.structs import FrameData, SkeletonData


def gen_alphapose_skeletons(input_folder: str, output_folder: str, cfg: GeneralConfig) -> None:
    """Generate AlphaPose skeleton files from all video files in input_folder."""
    pose_cfg = cfg.pose_config
    name_to_info = name_info_func_map.get(pose_cfg.dataset_name)
    if name_to_info is None:
        raise ValueError(f"Unsupported dataset_name: {pose_cfg.dataset_name!r}")
    if not os.path.isdir(input_folder):
        raise NotADirectoryError(f"Input folder not found: {input_folder!r}")
    if not os.path.isdir(output_folder):
        raise NotADirectoryError(f"Output folder not found: {output_folder!r}")

    files = sorted(
        os.path.join(input_folder, fn)
        for fn in os.listdir(input_folder)
        if not fn.startswith(".") and os.path.isfile(os.path.join(input_folder, fn))
    )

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
    pose = init_pose_model(device, ap_cfg, ap_cfg.weights_file)

    for file_i, file in tqdm(enumerate(files), total=len(files)):
        try:
            if file_i % 100 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

            dataset_info = name_to_info(file)
            if dataset_info is None:
                continue

            outfile = os.path.join(output_folder, f"{dataset_info.to_filename()}.{cfg.skeleton_type}.apskel.pkl")
            if os.path.exists(outfile):
                continue

            det_loader = DetectionLoader(
                file,
                detector,
                ap_cfg,
                opts,
                "video",
                pose_cfg.detector_batch_size,
                pose_cfg.detector_queue_size,
                1,
            )
            det_threads = det_loader.start()
            pose_data_queue, pose_thread = run_pose_worker(
                pose, det_loader, opts, pose_cfg.estimation_batch_size, pose_cfg.estimation_queue_size
            )

            frames: list[FrameData] = []
            try:
                for i in range(det_loader.datalen):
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
                dataset_info,
                file,
                det_loader.datalen,
                frames,
                len(frames),
                det_loader.frameSize,
            )
            data.save(outfile)
        except Exception as ex:
            print(file, file_i, ex)
            raise


def handle_generate(args: Namespace) -> bool:
    if not os.path.isdir(args.input_folder):
        print(f"{args.input_folder} does not exist")
        return False
    if not folder_check(args.output_folder):
        return False
    cfg = GeneralConfig.from_yaml_file(args.config)
    gen_alphapose_skeletons(args.input_folder, args.output_folder, cfg)
    return True
