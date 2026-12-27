"""Batched PyTorch feature extraction (GPU or CPU) for high-throughput training and evaluation."""
from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn

from datasets.pose_dataset import solve_feature_transform_requirements
from shared.skeletons import angles_map, bones_map, coco, ntu, ntu_coco


class BatchFeatureExtractor(nn.Module):
    """Computes skeleton features and ST-GCN++ / 2P-GCN input tensors on batched (B, M, T, V, C) tensors.

    Running this on GPU (or batched on CPU) eliminates per-sample Python/NumPy DataLoader overhead.
    """

    def __init__(
        self,
        skeleton_type: str,
        feature_list: Union[list[str], list[list[str]]],
        symmetry: bool = False,
        copy_pad: bool = False,
        norm_scale: float | None = None,
        norm_align: bool = False,
    ):
        super().__init__()
        self.skeleton_type = skeleton_type
        self.feature_list = feature_list
        self.is_branched = isinstance(feature_list[0], list)
        self.symmetry = symmetry
        self.copy_pad = copy_pad
        self.required = solve_feature_transform_requirements(feature_list)
        self.norm_scale = norm_scale
        self.norm_align = norm_align

        bone_pairs = bones_map[skeleton_type]
        self.register_buffer("bone_i1", torch.tensor([x for x, _ in bone_pairs], dtype=torch.long))
        self.register_buffer("bone_i2", torch.tensor([y for _, y in bone_pairs], dtype=torch.long))

        angle_defs, to_zero = angles_map[skeleton_type]
        self.register_buffer("ang_p1", torch.tensor([a[0] for a in angle_defs], dtype=torch.long))
        self.register_buffer("ang_p2", torch.tensor([a[1] for a in angle_defs], dtype=torch.long))
        self.register_buffer("ang_p3", torch.tensor([a[2] for a in angle_defs], dtype=torch.long))
        self.register_buffer("ang_zero", torch.tensor(list(to_zero), dtype=torch.long))

    def _center_joint(self, joints: torch.Tensor) -> torch.Tensor:
        if self.skeleton_type == "coco17":
            return 0.5 * (joints[..., 5, :] + joints[..., 6, :])
        if self.skeleton_type == "ntu":
            return joints[..., ntu.center, :]
        if self.skeleton_type == "ntu_coco":
            return joints[..., ntu_coco.center, :]
        raise ValueError(f"Unsupported skeleton_type: {self.skeleton_type!r}")

    def _motion(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[-3] > 1:
            out[..., 1:, :, :] = x[..., 1:, :, :] - x[..., :-1, :, :]
        return out

    def _accel(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        if x.shape[-3] > 2:
            out[..., 2:, :, :] = x[..., 2:, :, :] - 2.0 * x[..., 1:-1, :, :] + x[..., :-2, :, :]
        return out

    def _angles(self, joints: torch.Tensor) -> torch.Tensor:
        p2 = joints.index_select(-2, self.ang_p2)
        v1 = joints.index_select(-2, self.ang_p1) - p2
        v2 = joints.index_select(-2, self.ang_p3) - p2
        dot = (v1 * v2).sum(dim=-1)
        denom = torch.linalg.norm(v1, dim=-1) * torch.linalg.norm(v2, dim=-1)
        valid = denom > 1e-8
        cos = torch.where(valid, dot / denom.clamp_min(1e-8), torch.zeros_like(dot)).clamp(-1.0, 1.0)
        ang = torch.where(valid, torch.acos(cos), torch.zeros_like(cos))
        ang[..., self.ang_zero] = 0.0
        return (ang / (2.0 * torch.pi)).unsqueeze(-1)

    def _bone_angles(self, bones: torch.Tensor) -> torch.Tensor:
        mag = torch.linalg.norm(bones, dim=-1, keepdim=True)
        cos = torch.where(mag > 1e-8, bones / mag.clamp_min(1e-8), torch.zeros_like(bones)).clamp(-1.0, 1.0)
        return torch.acos(cos)

    def forward(self, joints: torch.Tensor) -> torch.Tensor:
        """Transform batched joints (B, M, T, V, C) into model-ready tensor."""
        x = joints
        if self.norm_scale is not None:
            x = x / self.norm_scale
            if self.norm_align:
                align_val = self._center_joint(x[..., 0, 0, :, :])
                x = x - align_val.unsqueeze(-2).unsqueeze(-2).unsqueeze(-2)

        feats: dict[str, torch.Tensor] = {"joints": x}
        for name in self.required:
            if name == "joints":
                continue
            elif name == "joints_relative":
                feats[name] = x - self._center_joint(x).unsqueeze(-2)
            elif name == "joint_motion":
                feats[name] = self._motion(x)
            elif name == "joint_accel":
                feats[name] = self._accel(x)
            elif name == "bones":
                feats[name] = x.index_select(-2, self.bone_i1) - x.index_select(-2, self.bone_i2)
            elif name == "bone_motion":
                feats[name] = self._motion(feats["bones"])
            elif name == "bone_accel":
                feats[name] = self._accel(feats["bones"])
            elif name == "angles":
                feats[name] = self._angles(x)
            elif name == "angles_motion":
                feats[name] = self._motion(feats["angles"])
            elif name == "bone_angles":
                feats[name] = self._bone_angles(feats["bones"])
            else:
                raise ValueError(f"Unsupported feature: {name!r}")

        if not self.is_branched:
            out = feats[self.feature_list[0]] if len(self.feature_list) == 1 else torch.cat(
                [feats[k] for k in self.feature_list], dim=-1
            )
            if out.shape[-4] == 1:
                pad = torch.zeros_like(out)
                out = torch.cat([out, pad], dim=-4)
            return out

        # Branched 2P-GCN layout: (B, n_branches, C_branch, T, 2*V, M_out)
        b_size, m_in, t_len, v_cnt, _ = x.shape
        m_out = 2 if self.symmetry else 1
        branch_tensors = []
        for branch in self.feature_list:
            cat = torch.cat([feats[k] for k in branch], dim=-1)  # (B, M, T, V, C)
            cat = cat.permute(0, 4, 2, 3, 1)  # (B, C, T, V, M)
            p0 = cat[..., 0]
            if m_in >= 2:
                p1 = cat[..., 1]
            elif self.copy_pad:
                p1 = p0
            else:
                p1 = torch.zeros_like(p0)
            pair0 = torch.cat([p0, p1], dim=-1).unsqueeze(-1)  # (B, C, T, 2*V, 1)
            if self.symmetry:
                pair1 = torch.cat([p1, p0], dim=-1).unsqueeze(-1)
                branch_tensors.append(torch.cat([pair0, pair1], dim=-1))
            else:
                branch_tensors.append(pair0)
        return torch.stack(branch_tensors, dim=1)
