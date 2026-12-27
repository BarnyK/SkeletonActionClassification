from __future__ import annotations

from typing import Optional

import torch
from alphapose.models import builder
from detector.yolo_api import YOLODetector
from easydict import EasyDict

from shared.helpers import update_config


def init_detector(opts: EasyDict, detector_cfg: EasyDict):
    return YOLODetector(detector_cfg, opts)


def init_pose_model(device: torch.device, general_config: EasyDict, weights_file: str):
    pose_model = builder.build_sppe(
        general_config.MODEL, preset_cfg=general_config.DATA_PRESET
    )
    pose_model.load_state_dict(torch.load(weights_file, map_location=device))
    pose_model.to(device)
    pose_model.eval()
    return pose_model


def read_ap_configs(
    skeleton_type: str = "coco17",
    device: Optional[torch.device] = None,
    det_config: str = "./configs/detector/yolov3-spp.cfg",
    det_weight: str = "./weights/detector/yolov3-spp.weights",
    est_config: str = "./configs/alphapose/256x192_res50_lr1e-3_1x.yaml",
    est_weight: str = "./weights/alphapose/fast_res50_256x192.pth",
):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    opts = EasyDict()
    opts.device = device
    opts.sp = True
    opts.tracking = False
    if device.type == "cuda" and torch.cuda.is_available():
        opts.gpus = [device.index if device.index is not None else 0]
    else:
        opts.gpus = [-1]

    detector_cfg = EasyDict()
    detector_cfg.CONFIG = det_config
    detector_cfg.WEIGHTS = det_weight
    detector_cfg.INP_DIM = 608
    detector_cfg.NMS_THRES = 0.6
    detector_cfg.CONFIDENCE = 0.1
    detector_cfg.NUM_CLASSES = 80

    if skeleton_type == "coco17":
        general_config = update_config(est_config)
        general_config.weights_file = est_weight
    else:
        raise ValueError(f"Unsupported AlphaPose skeleton_type: {skeleton_type!r}")

    return general_config, detector_cfg, opts
