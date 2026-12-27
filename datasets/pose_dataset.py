from __future__ import annotations

import pickle
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.sampler import Sampler
from datasets.transform_wrappers import PoseTransform, TransformsDict
from preprocessing.normalizations import no_norm
from shared.helpers import flatten_list


def solve_feature_transform_requirements(feature_list: Union[list[str], list[list[str]]]) -> list[str]:
    """Return topologically ordered list of required feature transformation names."""
    flat = flatten_list(feature_list)
    for feat in flat:
        if feat not in TransformsDict:
            raise ValueError(f"Unsupported feature: {feat!r}")

    visited: set[str] = set()
    order: list[str] = []

    def dfs(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for req in TransformsDict[name].requires:
            dfs(req.name)
        order.append(name)

    for feat in flat:
        dfs(feat)
    return order


def transform_to_stgcn_input(feature_dictionary: dict[str, np.ndarray], feature_list: list[str]) -> np.ndarray:
    features = (
        feature_dictionary[feature_list[0]]
        if len(feature_list) == 1
        else np.concatenate([feature_dictionary[k] for k in feature_list], axis=-1)
    )
    m = features.shape[-4]
    if m == 1:
        *lead, _, t, v, c = features.shape
        padded = np.zeros((*lead, 2, t, v, c), dtype=np.float32)
        padded[..., 0, :, :, :] = features[..., 0, :, :, :]
        return padded
    if m > 2:
        return np.ascontiguousarray(features[..., :2, :, :, :], dtype=np.float32)
    return np.ascontiguousarray(features, dtype=np.float32)


def transform_to_tpgcn_input(
    feature_dictionary: dict[str, np.ndarray],
    feature_list: list[list[str]],
    symmetry: bool,
    copy_pad: bool,
) -> np.ndarray:
    """Vectorized 2P-GCN branch assembly for both 4D (M, T, V, C) and 5D (S, M, T, V, C) inputs."""
    og_features = feature_dictionary["joints"]
    has_clips = og_features.ndim == 5
    *lead, m_in, t, v, _ = og_features.shape

    branch_channels = [sum(feature_dictionary[k].shape[-1] for k in branch) for branch in feature_list]
    if len(set(branch_channels)) != 1:
        raise ValueError(f"All 2P-GCN branches must have equal channel counts, got {branch_channels}")
    c_total = branch_channels[0]
    n_branches = len(feature_list)
    m_out = 2 if symmetry else 1

    out_shape = (*lead, n_branches, c_total, t, v * 2, m_out)
    new_features = np.zeros(out_shape, dtype=np.float32)

    for bi, branch in enumerate(feature_list):
        c_offset = 0
        for feat_name in branch:
            arr = feature_dictionary[feat_name]
            c_feat = arr.shape[-1]
            # Move channels before (T, V): (..., M, T, V, C) -> (..., C, T, V, M)
            if has_clips:
                # (S, M, T, V, C) -> (S, C, T, V, M)
                arr_t = np.transpose(arr, (0, 4, 2, 3, 1))
                p0 = arr_t[..., 0]
                p1 = arr_t[..., 1] if m_in >= 2 else (p0 if copy_pad else None)
                new_features[:, bi, c_offset : c_offset + c_feat, :, :v, 0] = p0
                if p1 is not None:
                    new_features[:, bi, c_offset : c_offset + c_feat, :, v:, 0] = p1
                if symmetry:
                    new_features[:, bi, c_offset : c_offset + c_feat, :, v:, 1] = p0
                    if p1 is not None:
                        new_features[:, bi, c_offset : c_offset + c_feat, :, :v, 1] = p1
            else:
                # (M, T, V, C) -> (C, T, V, M)
                arr_t = np.transpose(arr, (3, 1, 2, 0))
                p0 = arr_t[..., 0]
                p1 = arr_t[..., 1] if m_in >= 2 else (p0 if copy_pad else None)
                new_features[bi, c_offset : c_offset + c_feat, :, :v, 0] = p0
                if p1 is not None:
                    new_features[bi, c_offset : c_offset + c_feat, :, v:, 0] = p1
                if symmetry:
                    new_features[bi, c_offset : c_offset + c_feat, :, v:, 1] = p0
                    if p1 is not None:
                        new_features[bi, c_offset : c_offset + c_feat, :, :v, 1] = p1
            c_offset += c_feat

    return new_features


def create_tpgcn_branches(
    feature_dictionary: dict[str, np.ndarray],
    feature_list: list[list[str]],
    og_features: np.ndarray,
    symmetry: bool,
    copy_pad: bool,
    s: Optional[int] = None,
) -> np.ndarray:
    """Backward-compatible wrapper for assembling 2P-GCN branches."""
    if s is not None:
        sliced = {k: v[s] for k, v in feature_dictionary.items()}
        return transform_to_tpgcn_input(sliced, feature_list, symmetry, copy_pad)
    return transform_to_tpgcn_input(feature_dictionary, feature_list, symmetry, copy_pad)


class PoseDataset(Dataset):
    def __init__(
        self,
        data_file: str,
        feature_list: Union[list[str], list[list[str]]],
        sampler: Sampler,
        augments: list = (),
        symmetry: bool = False,
        norm_func=no_norm,
        return_info: bool = False,
        copy_pad: bool = False,
        label_translation: Optional[dict[int, int]] = None,
    ):
        if not feature_list:
            raise ValueError("feature_list cannot be empty")
        with open(data_file, "rb") as f:
            data = pickle.load(f)

        self.labels = data["action"]
        self.points = data["poseXY"]
        self.dataset_info = data["dataset_info"]
        self.skeleton_type = data.get("skeleton_type", "coco17")

        if len(self.labels) != len(self.points):
            raise ValueError(f"Mismatched labels ({len(self.labels)}) and points ({len(self.points)})")

        self.sampler = sampler
        self.augments = list(augments)
        self.symmetry = symmetry
        self.feature_list = feature_list
        self.flat_feature_list = flatten_list(feature_list)
        self.is_branched = isinstance(self.feature_list[0], list)
        self._use_fused_4branch = (
            self.is_branched
            and self.feature_list
            == [
                ["joints", "joints_relative"],
                ["joint_motion", "joint_accel"],
                ["bones", "bone_motion"],
                ["bones", "bone_accel"],
            ]
        )

        self.required_transforms = solve_feature_transform_requirements(self.feature_list)
        self.transforms: dict[str, PoseTransform] = {
            name: TransformsDict[name](self.skeleton_type) for name in self.required_transforms
        }

        if label_translation is not None:
            self.label_translation = dict(label_translation)
        else:
            unique_labels = sorted(set(self.labels))
            self.label_translation = {x: i for i, x in enumerate(unique_labels)}

        self.norm_func = norm_func
        self.return_info = return_info
        self.copy_pad = copy_pad

    def num_classes(self) -> int:
        return len(self.label_translation)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        label = self.labels[idx]
        points = self.norm_func(self.points[idx])

        for augment in self.augments:
            points = augment(points)

        features = self.sampler(points)
        if isinstance(features, list):
            features = np.stack(features)

        out = None
        if self._use_fused_4branch and features.ndim == 4:
            from preprocessing.fast_ops import fused_tpgcn_4branch
            out = fused_tpgcn_4branch(features, self.skeleton_type, self.symmetry, self.copy_pad)

        if out is None:
            feature_dictionary = {"joints": features}
            for feat in self.required_transforms:
                self.transforms[feat](feature_dictionary)

            if self.is_branched:
                out = transform_to_tpgcn_input(feature_dictionary, self.feature_list, self.symmetry, self.copy_pad)
            elif isinstance(self.feature_list[0], str):
                out = transform_to_stgcn_input(feature_dictionary, self.feature_list)
            else:
                raise ValueError(f"Unsupported feature_list element type: {type(self.feature_list[0]).__name__}")

        tensor = torch.from_numpy(out)
        if tensor.dtype != torch.float32:
            tensor = tensor.float()

        mapped_label = self.label_translation[label]
        if self.return_info:
            return tensor, mapped_label, label, idx, self.dataset_info[idx]
        return tensor, mapped_label, label

