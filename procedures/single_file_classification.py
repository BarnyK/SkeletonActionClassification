from __future__ import annotations

import os
import queue
import time
from argparse import Namespace
from collections import defaultdict
from copy import deepcopy
from queue import Queue
from threading import Thread
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from datasets.pose_dataset import (
    solve_feature_transform_requirements,
    transform_to_stgcn_input,
    transform_to_tpgcn_input,
)
from datasets.transform_wrappers import TransformsDict
from pose_estimation import DetectionLoader, init_detector, init_pose_model, read_ap_configs, run_pose_worker
from preprocessing.normalizations import create_norm_func, setup_norm_func
from procedures.config import GeneralConfig
from procedures.training import build_model, load_model
from procedures.utils.prep import preprocess_data_rest, preprocess_per_frame
from shared.dataset_statics import adjusted_actions_maps
from shared.helpers import calculate_interval, fill_frames, swap_extension
from shared.structs import FrameData, SkeletonData
from shared.visualize_skeleton_file import Visualizer


def window_worker(q: Queue, datalen: int, pose_data_queue: Queue, cfg: GeneralConfig) -> None:
    """Read results from pose detection, apply per-frame preprocessing, and emit overlapping windows."""
    window: list[FrameData] = []
    length = cfg.samples_per_window
    interlace = cfg.interlace
    try:
        for i in tqdm(range(datalen)):
            data = pose_data_queue.get()
            if data is None:
                break
            fd = FrameData(i, len(data), data)
            preprocess_per_frame(fd, cfg)
            window.append(fd)
            if len(window) == length:
                q.put(window)
                window = window[-interlace:] if interlace > 0 else []
        if len(window) > interlace:
            q.put(window)
    finally:
        q.put(None)


def run_window_worker(datalen: int, pose_data_queue: Queue, cfg: GeneralConfig) -> tuple[Queue, Thread]:
    cfg_copy = deepcopy(cfg)
    q: Queue = Queue(16)
    window_worker_thread = Thread(target=window_worker, args=(q, datalen, pose_data_queue, cfg_copy))
    window_worker_thread.start()
    return q, window_worker_thread


def calculate_frame_results(
    frame_results: list[Optional[int]],
    to_index: int,
    frame_windows: dict[int, list[int]],
    window_results: dict[int, tuple],
) -> tuple[list[Optional[int]], int]:
    """Calculate per-frame class IDs by averaging softmax probabilities across all covering windows."""
    cache: dict[tuple[int, ...], Optional[int]] = {}
    start_index = len(frame_results)
    for index in range(start_index, to_index):
        windows = tuple(frame_windows[index])
        if windows in cache:
            frame_results.append(cache[windows])
            continue
        windows_data = [window_results[window_id][2] for window_id in windows if window_results[window_id][2] is not None]
        if not windows_data:
            frame_results.append(None)
            cache[windows] = None
            continue
        stacked_data = torch.stack(windows_data)
        probs = torch.nn.functional.softmax(stacked_data, dim=1)
        result = int(probs.sum(dim=0).argmax(dim=0).item())
        frame_results.append(result)
        cache[windows] = result

    return frame_results, start_index


def get_per_frame_results(window_results: dict[int, tuple], frame_windows: dict[int, list[int]]) -> list[torch.Tensor]:
    """Return per-frame averaged probability vectors."""
    cache: dict[tuple[int, ...], Optional[torch.Tensor]] = {}
    per_frame_results: list[Optional[torch.Tensor]] = []
    for index in sorted(frame_windows.keys()):
        windows = tuple(frame_windows[index])
        if windows in cache:
            per_frame_results.append(cache[windows])
            continue

        windows_data = [window_results[window_id][2] for window_id in windows if window_results[window_id][2] is not None]
        if not windows_data:
            per_frame_results.append(None)
            cache[windows] = None
            continue

        stacked_data = torch.stack(windows_data)
        probs = torch.nn.functional.softmax(stacked_data, dim=1).mean(dim=0)
        per_frame_results.append(probs)
        cache[windows] = probs

    any_res = next((x for x in per_frame_results if x is not None), None)
    if any_res is None:
        return []
    return [x if x is not None else torch.zeros_like(any_res) for x in per_frame_results]


def calculate_total_result(window_results: dict[int, tuple]) -> Optional[int]:
    """Calculate overall video action class ID across all non-empty windows."""
    valid_logits = [res for _, _, res, _ in window_results.values() if res is not None]
    if not valid_logits:
        return None
    whole_data = torch.stack(valid_logits)
    whole_probs = torch.nn.functional.softmax(whole_data, dim=1)
    return int(whole_probs.sum(dim=0).argmax().item())


def _drain_queue(q: Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def close_(queues: dict[str, Queue]) -> None:
    for name, q in queues.items():
        _drain_queue(q)
        if name == "prep":
            q.put([None] * 4)
        elif name in ("det", "post"):
            q.put([None] * 5)
        else:
            q.put(None)


def single_file_classification(
    video_file: str,
    cfg: GeneralConfig,
    model_path: Optional[str] = None,
    save_file: Optional[str] = None,
    result_method: str = "window",
    window_save_file: Optional[str] = None,
) -> Optional[float]:
    if not os.path.isfile(video_file):
        raise FileNotFoundError(f"Video file not found: {video_file!r}")

    device = torch.device(cfg.device)
    frame_interval = calculate_interval(cfg.window_length, cfg.samples_per_window)
    det_loader, pose_data_queue, ap_threads = create_alphapose_workers(cfg, device, video_file, frame_interval)
    window_queue, window_thread = run_window_worker(det_loader.length, pose_data_queue, cfg)

    model, norm_func = create_model_norm(cfg, device, model_path)
    required_transforms = solve_feature_transform_requirements(cfg.features)
    transforms = {key: TransformsDict[key](cfg.skeleton_type) for key in required_transforms}

    start_time = time.perf_counter()
    window_count = 0
    unique_frames: list[FrameData] = []
    seen_seq_ids: set[int] = set()
    frame_windows_mapping: dict[int, list[int]] = defaultdict(list)
    window_results: dict[int, tuple] = {}
    frame_results: list[Optional[int]] = []

    visualizer = Visualizer(video_file, cfg.skeleton_type, frame_interval, True, save_file)
    vis_thread = visualizer.run_visualize()

    all_threads = {
        "prep": ap_threads[0],
        "det": ap_threads[1],
        "post": ap_threads[2],
        "pose": ap_threads[3],
        "window": window_thread,
        "vis": vis_thread,
    }
    all_queues = {
        "prep": det_loader.image_queue,
        "det": det_loader.det_queue,
        "post": det_loader.pose_queue,
        "pose": pose_data_queue,
        "window": window_queue,
        "vis": visualizer.queue,
    }

    def _record_empty_window(start_f: int, end_f: int, flush_to: int) -> None:
        nonlocal window_count, frame_results
        window_results[window_count] = (start_f, end_f, None, None)
        window_count += 1
        frame_results, start_idx = calculate_frame_results(
            frame_results, flush_to, frame_windows_mapping, window_results
        )
        add_action_data(cfg.dataset, frame_results, start_idx, flush_to, unique_frames, visualizer)

    try:
        while True:
            frames: Optional[list[FrameData]] = window_queue.get()
            if frames is None:
                break
            for frame in frames:
                frame_windows_mapping[frame.seqId].append(window_count)
                if frame.seqId not in seen_seq_ids:
                    seen_seq_ids.add(frame.seqId)
                    unique_frames.append(deepcopy(frame))
            start_frame, end_frame = frames[0].seqId, frames[-1].seqId

            data = SkeletonData(
                "estimated",
                cfg.skeleton_type,
                None,
                video_file,
                len(frames),
                deepcopy(frames),
                len(frames),
                det_loader.frameSize,
                frame_interval,
            )

            if data.no_bodies():
                _record_empty_window(start_frame, end_frame, frames[0].seqId)
                continue

            if data.length != cfg.samples_per_window:
                fill_frames(data, cfg.samples_per_window)

            preprocess_data_rest(data, cfg.prep_config)
            points = data.to_matrix()
            if points is None:
                _record_empty_window(start_frame, end_frame, frames[0].seqId)
                continue

            features = prepare_features(cfg, norm_func, points, required_transforms, transforms).to(
                device, non_blocking=True
            )
            with torch.inference_mode():
                out = model(features)
                k_eff = min(5, out.size(1))
                top5 = torch.topk(out, k_eff, dim=1).indices

            top5_tuple = tuple(top5[0].tolist())
            window_results[window_count] = (start_frame, end_frame, out[0].cpu(), top5_tuple)
            window_count += 1

            frame_results, start_index = calculate_frame_results(
                frame_results, frames[0].seqId, frame_windows_mapping, window_results
            )
            add_action_data(cfg.dataset, frame_results, start_index, frames[0].seqId, unique_frames, visualizer)
    except KeyboardInterrupt:
        visualizer.stop()
        det_loader.terminate()
        close_(all_queues)
        for name, thread in all_threads.items():
            thread.join(timeout=3.0)
            if thread.is_alive():
                print(f"{name} thread is still alive")
        return None

    frame_results, start_index = calculate_frame_results(
        frame_results, len(frame_windows_mapping), frame_windows_mapping, window_results
    )
    add_action_data(cfg.dataset, frame_results, start_index, len(frame_windows_mapping), unique_frames, visualizer)
    mean_class_id = calculate_total_result(window_results)

    elapsed = max(time.perf_counter() - start_time, 1e-9)
    fps = len(unique_frames) / elapsed
    action_label = adjusted_actions_maps[cfg.dataset].get(mean_class_id, "None") if mean_class_id is not None else "None"
    print("FPS: ", fps)
    print("Average action in the video: ", action_label)

    if visualizer.save_file:
        total_data = SkeletonData(
            "estimated",
            cfg.skeleton_type,
            None,
            video_file,
            len(unique_frames),
            unique_frames,
            len(unique_frames),
            det_loader.frameSize,
            frame_interval,
        )
        for frame in total_data.frames:
            if result_method == "mean":
                frame.text = action_label
            visualizer.put(frame)

        skeleton_filename = swap_extension(save_file, "apskel.pkl")
        total_data.save(skeleton_filename)
    visualizer.put(None)

    if window_save_file:
        per_frame = get_per_frame_results(window_results, frame_windows_mapping)
        if per_frame:
            whole_data = np.stack([t.numpy() for t in per_frame])
            with open(window_save_file, "wb") as f:
                np.save(f, whole_data)

    for name, q in all_queues.items():
        if name != "vis":
            _drain_queue(q)

    det_loader.terminate()
    for name, thread in all_threads.items():
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
    return fps


def add_action_data(dataset, frame_results, start_index, end_index, unique_frames, visualizer) -> None:
    for i in range(start_index, end_index):
        action_name = adjusted_actions_maps[dataset].get(frame_results[i], "None")
        unique_frames[i].text = action_name
        if not visualizer.save_file:
            visualizer.put(unique_frames[i])


def prepare_features(cfg, norm_func, points, required_transforms, transforms) -> torch.Tensor:
    points = norm_func(points)
    feature_dictionary = {"joints": points}
    for feature in required_transforms:
        transforms[feature](feature_dictionary)
    if isinstance(cfg.features[0], str):
        features = transform_to_stgcn_input(feature_dictionary, cfg.features)
    elif isinstance(cfg.features[0], list):
        features = transform_to_tpgcn_input(feature_dictionary, cfg.features, cfg.symmetry_processing, cfg.copy_pad)
    else:
        raise ValueError("Invalid cfg.features format")
    return torch.from_numpy(features).float().unsqueeze(0)


def create_model_norm(cfg: GeneralConfig, device: torch.device, model_path: Optional[str] = None):
    norm_func = create_norm_func(cfg.normalization_type)
    if not model_path:
        model_path = cfg.best_model_path
    state_dict = load_model(model_path, None, None, None, "cpu")
    net_state = state_dict["net"] if isinstance(state_dict, dict) and "net" in state_dict else state_dict
    if isinstance(state_dict, dict) and "label_translation" in state_dict:
        num_classes = len(state_dict["label_translation"])
    else:
        last_key = list(net_state.keys())[-1]
        num_classes = net_state[last_key].shape[0]
    in_coords = 3 if getattr(cfg.prep_config, "use_3d_points", False) else 2
    model = build_model(cfg, num_classes, in_coords)
    model.load_state_dict(net_state)
    model.to(device)
    model.eval()
    if isinstance(state_dict, dict) and (norm_state_dict := state_dict.get("normalization")):
        setup_norm_func(norm_func, state_dict=norm_state_dict)
    else:
        setup_norm_func(norm_func, train_file=cfg.train_config.train_file)
    return model, norm_func


def create_alphapose_workers(
    cfg: GeneralConfig,
    device: torch.device,
    filename: str,
    frame_interval: int,
) -> tuple[DetectionLoader, Queue, list[Thread]]:
    pose_cfg = cfg.pose_config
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
    pose_model = init_pose_model(device, ap_cfg, ap_cfg.weights_file)
    pose_data_queue, pose_thread = run_pose_worker(
        pose_model, det_loader, opts, pose_cfg.estimation_batch_size, pose_cfg.estimation_queue_size
    )
    return det_loader, pose_data_queue, [*det_threads, pose_thread]


def handle_classify(args: Namespace) -> bool:
    cfg = GeneralConfig.from_yaml_file(args.config)
    if not os.path.isfile(args.video_file):
        print(f"{args.video_file} does not exist")
        return False
    if args.model and not os.path.isfile(args.model):
        print(f"{args.model} does not exist")
        return False
    if args.save_file and not os.path.isdir(os.path.dirname(args.save_file) or "."):
        print(f"Folder for {args.save_file} does not exist")
        return False
    if args.window_save_file and not os.path.isdir(os.path.dirname(args.window_save_file) or "."):
        print(f"Folder for {args.window_save_file} does not exist")
        return False
    if args.window_length is not None:
        if args.window_length <= 0:
            print("Incorrect window length value (must be > 0).")
            return False
        cfg.window_length = args.window_length
    if args.samples is not None:
        if args.samples <= 0:
            print("Incorrect samples value (must be > 0).")
            return False
        cfg.samples_per_window = args.samples
    if args.interlace is not None:
        if args.interlace < 0 or args.interlace >= cfg.samples_per_window:
            print("Incorrect interlace value (must be >= 0 and < samples_per_window).")
            return False
        cfg.interlace = args.interlace

    single_file_classification(
        args.video_file,
        cfg,
        args.model or None,
        args.save_file or None,
        args.method,
        args.window_save_file or None,
    )
    return True
