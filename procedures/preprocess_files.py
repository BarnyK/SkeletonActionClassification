from __future__ import annotations

import multiprocessing
import os
import pickle
from argparse import Namespace
from functools import partial
from typing import Union

from tqdm import tqdm

import shared.dataset_statics
from pose_estimation import ntu_loader
from procedures.config import GeneralConfig, PreprocessConfig
from procedures.utils.prep import preprocess_data_ap, preprocess_data_ntu
from shared.dataset_info import name_to_ntu_data
from shared.helpers import folder_check
from shared.structs import SkeletonData


def preprocess_file(in_file: str, cfg: PreprocessConfig, return_raw_data: bool = False):
    if cfg.alphapose_skeletons:
        data = SkeletonData.load(in_file)
        data = preprocess_data_ap(data, cfg)
    else:
        data = ntu_loader.read_file(in_file)
        data = preprocess_data_ntu(data, cfg)

    if data.no_bodies():
        tqdm.write(f"Empty bodies in: {in_file}")
        return None
    try:
        mat = data.to_matrix()
        conf_mat = data.to_matrix_confidences()
        if mat is None or conf_mat is None:
            tqdm.write(f"Empty bodies in: {in_file}")
            return None
    except ValueError as err:
        tqdm.write(f"Failed matrix conversion in {in_file}: {err}")
        return None

    if return_raw_data:
        return data
    return data.dataset_info, mat, conf_mat, data.type, data.original_image_shape


def preprocess_files_to_file(files: list[str], output_path: str, cfg: PreprocessConfig) -> None:
    if not os.path.isdir(output_path):
        raise NotADirectoryError(f"Output path is not a directory: {output_path!r}")
    for file in files:
        out_file = os.path.join(output_path, os.path.basename(file))
        data = preprocess_file(file, cfg, return_raw_data=True)
        if not isinstance(data, SkeletonData):
            print(f"Skipping {file}: preprocessing produced no valid skeletons")
            continue
        data.save(out_file)


def _collect_input_files(input_path: Union[str, list[str]]) -> list[str]:
    dirs = [input_path] if isinstance(input_path, str) else list(input_path)
    files: list[str] = []
    for d in dirs:
        for name in sorted(os.listdir(d)):
            if name.startswith("."):
                continue
            full = os.path.join(d, name)
            if os.path.isfile(full):
                files.append(full)
    return files


def preprocess_files(input_path: Union[str, list[str]], output_path: str, cfg: PreprocessConfig) -> None:
    if not os.path.isdir(output_path):
        raise NotADirectoryError(f"Output path is not a directory: {output_path!r}")
    files = _collect_input_files(input_path)

    if cfg.remove_missing_from_file and cfg.missing_file:
        with open(cfg.missing_file) as f:
            missing_files = {
                line.strip()
                for line in f
                if line.strip() and len(line.strip().split()) == 1
            }
        files = [
            fp
            for fp in files
            if not ((info := name_to_ntu_data(fp)) and info.to_filename() in missing_files)
        ]

    strategies = [cfg.split_strategy] if isinstance(cfg.split_strategy, str) else list(cfg.split_strategy)

    if cfg.processes <= 0 or len(files) <= 1:
        raw_results = [preprocess_file(file, cfg) for file in tqdm(files)]
    else:
        chunksize = max(1, min(32, len(files) // (cfg.processes * 4) or 1))
        with multiprocessing.Pool(processes=cfg.processes) as pool:
            raw_results = list(
                tqdm(pool.imap(partial(preprocess_file, cfg=cfg), files, chunksize=chunksize), total=len(files))
            )

    results = [r for r in raw_results if r is not None]

    for strategy in strategies:
        split_func = shared.dataset_statics.split_map[strategy]
        train_split, test_split = split_func(results)
        tqdm.write(f"{strategy}: {len(train_split['action']) + len(test_split['action'])}")
        tqdm.write(f"\tTrain: {len(train_split['action'])}")
        tqdm.write(f"\tTest: {len(test_split['action'])}")

        if train_split["action"]:
            train_filename = os.path.join(output_path, f"{strategy}.train.pkl")
            with open(train_filename, "wb") as f:
                pickle.dump(train_split, f, protocol=pickle.HIGHEST_PROTOCOL)

        if test_split["action"]:
            test_filename = os.path.join(output_path, f"{strategy}.test.pkl")
            with open(test_filename, "wb") as f:
                pickle.dump(test_split, f, protocol=pickle.HIGHEST_PROTOCOL)


def handle_preprocess(args: Namespace) -> bool:
    if not args.inputs:
        print("No inputs provided.")
        return False
    cfg = GeneralConfig.from_yaml_file(args.config)
    prep_cfg = cfg.prep_config
    if args.processes != -1:
        prep_cfg = prep_cfg.model_copy(update={"processes": args.processes}) if hasattr(prep_cfg, "model_copy") else prep_cfg
        if not hasattr(prep_cfg, "model_copy"):
            prep_cfg.processes = args.processes

    dir_check = [os.path.isdir(x) for x in args.inputs]
    file_check = [os.path.isfile(x) for x in args.inputs]

    if not folder_check(args.save_path):
        return False
    if all(dir_check):
        preprocess_files(args.inputs, args.save_path, prep_cfg)
        return True
    if all(file_check):
        preprocess_files_to_file(args.inputs, args.save_path, prep_cfg)
        return True

    print("Inputs are invalid.")
    if any(file_check) or any(dir_check):
        print("Inputs contain both files and directories")
    else:
        print("Some of the paths are invalid")
    return False
