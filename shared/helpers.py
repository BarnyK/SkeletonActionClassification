from __future__ import annotations

import os
import re
from os import path
from pathlib import Path

import yaml
from easydict import EasyDict as edict

from shared.dataset_info import DatasetInfo
from shared.structs import FrameData, SkeletonData


def update_config(config_file: str):
    with open(config_file) as f:
        return edict(yaml.safe_load(f))


def create_ntu_outfile_name(output_folder: str, dataset_info: DatasetInfo, skeleton_type: str) -> str:
    filename = dataset_info.to_ntu_filename()
    file = f"{filename}.{skeleton_type}.apskel.pkl"
    return path.join(output_folder, file)


def get_outfile_name(filepath: str, output_folder: str, skeleton_type: str) -> str:
    filename = path.split(filepath)[-1]
    no_ext_filename = path.splitext(filename)[0]
    filename = f"{no_ext_filename}.{skeleton_type}.apskel.pkl"
    return path.join(output_folder, filename)


def calculate_interval(length: int, samples: int) -> int:
    if samples <= 0:
        raise ValueError(f"samples must be positive, got {samples}")
    i = 1
    while samples < length:
        samples *= 2
        i += 1
    return i


def parse_training_log(filename: str):
    with open(filename) as f:
        file = f.read()

    stats_regex = re.compile(r"\[(?P<epoch>[0-9]+)\] - (.*) - (\d+\.\d+),(\d+\.\d+),(\d+\.\d+)")
    stats_match = stats_regex.findall(file)

    time_regex = re.compile(r"\[([0-9]+)\] - (.*) - (\d+\:\d+\:\d+\.\d+)")
    times = time_regex.findall(file)

    stats = [(int(x[0]), x[1], float(x[2]), float(x[3]), float(x[4])) for x in stats_match]

    train_stats = [x for x in stats if "train" in x[1]]
    train_times = [x for x in times if "train" in x[1]]

    eval_stats = [x for x in stats if "eval" in x[1]]
    eval_times = [x for x in times if "eval" in x[1]]

    return train_stats, train_times, eval_stats, eval_times


def folder_check(folder: str) -> bool:
    """Ensure folder exists, creating parent directories if needed."""
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
    except OSError as ex:
        print(f"{folder} does not exist and couldn't be created: {ex}")
        return False
    return True


def tuple_list_to_dict(lista: list[tuple], keys: list[str]) -> dict[str, list]:
    return {key: [x[i] for x in lista] for i, key in enumerate(keys)}


def flatten_list(in_list: list) -> list:
    if len(in_list) == 0 or not isinstance(in_list[0], list):
        return in_list
    return [x for hid_list in in_list for x in hid_list]


def fill_frames(data: SkeletonData, size: int) -> None:
    seq = data.frames[-1].seqId if data.frames else -1
    for i in range(size - len(data.frames)):
        data.frames.append(FrameData(seq + i + 1, 0, []))
    data.length = data.lengthB = size


def swap_extension(filename: str, new_ext: str) -> str:
    file_no_ext, _ = os.path.splitext(filename)
    return f"{file_no_ext}.{new_ext.lstrip('.')}"

