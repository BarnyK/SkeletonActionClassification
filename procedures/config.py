from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shared.dataset_statics import all_splits


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


class EvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_file: str = ""
    test_batch_size: int = Field(default=128, gt=0)
    test_clips_count: int = Field(default=8, gt=0)
    eval_interval: int = Field(default=1, gt=0)
    eval_last_n: int = Field(default=10, ge=0)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=80, gt=0)
    train_file: str = ""
    train_batch_size: int = Field(default=64, gt=0)
    num_workers: int = Field(default=4, ge=0)

    sgd_lr: float = Field(default=0.1, gt=0.0)
    sgd_momentum: float = Field(default=0.9, ge=0.0)
    sgd_weight_decay: float = Field(default=0.0002, ge=0.0)
    sgd_nesterov: bool = True

    cosine_shed_eta_min: float = Field(default=0.0001, ge=0.0)

    use_scale_augment: bool = False
    scale_value: float = Field(default=0.2, ge=0.0)
    keep_best_n: int = Field(default=5, ge=0)

    use_amp: bool = False
    use_compile: bool = False


class PreprocessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    processes: int = Field(default=12, ge=0)
    missing_file: str = ""
    split_strategy: list[str] = Field(default_factory=lambda: list(all_splits))

    use_box_conf: bool = True
    box_conf_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    box_conf_max_total: float = Field(default=0.9, ge=0.0, le=1.0)
    box_conf_max_frames: float = Field(default=0.9, ge=0.0, le=1.0)

    use_max_pose_conf: bool = True
    max_pose_conf_threshold: float = Field(default=0.55, ge=0.0, le=1.0)

    use_nms: bool = True

    use_tracking: bool = True
    pose_tracking_threshold: int = Field(default=90, gt=0)
    pose_tracking_width_ratio: float = Field(default=1.8, gt=0.0)
    pose_tracking_height_ratio: float = Field(default=0.55, gt=0.0)

    use_motion_selection: bool = True
    use_size_selection: bool = False
    use_confidence_selection: bool = False
    use_order_selection: bool = False
    max_body_count: int = Field(default=2, gt=0)
    keypoint_fill_type: Literal["interpolation", "mice", "knn", "none", "zero"] = "interpolation"

    transform_to_combined: bool = False
    alphapose_skeletons: bool = True
    remove_missing_from_file: bool = False
    use_3d_points: bool = False

    @field_validator("split_strategy", mode="before")
    @classmethod
    def _coerce_split_strategy(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        return list(value)


class PoseEstimationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = "ntu"
    detector_cfg: str = "./configs/detector/yolov3-spp.cfg"
    detector_weights: str = "./weights/detector/yolov3-spp.weights"

    estimation_cfg: str = "./configs/alphapose/256x192_res50_lr1e-3_1x.yaml"
    estimation_weights: str = "./weights/alphapose/fast_res50_256x192.pth"

    detector_batch_size: int = Field(default=5, gt=0)
    detector_queue_size: int = Field(default=256, gt=0)

    estimation_batch_size: int = Field(default=8, gt=0)
    estimation_queue_size: int = Field(default=64, gt=0)


_NON_CRITICAL_PATHS = frozenset({
    "device",
    "interlace",
    "name",
    "log_folder",
    "pose_config.detector_batch_size",
    "pose_config.detector_queue_size",
    "pose_config.estimation_batch_size",
    "pose_config.estimation_queue_size",
    "eval_config.test_batch_size",
    "eval_config.eval_interval",
    "eval_config.eval_last_n",
    "train_config.num_workers",
    "train_config.use_amp",
    "train_config.use_compile",
})


class GeneralConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "default"
    skeleton_type: Literal["coco17", "ntu", "ntu_coco"] = "coco17"
    model_type: Literal["stgcnpp", "2pgcn"] = "stgcnpp"
    device: str = "cuda:0"
    features: Union[list[str], list[list[str]]] = Field(default_factory=lambda: ["joints"])
    window_length: int = Field(default=64, gt=0)
    samples_per_window: int = Field(default=32, gt=0)
    interlace: int = Field(default=16, ge=0)
    symmetry_processing: bool = False
    copy_pad: bool = False
    labeling: Literal["distance", "spatial"] = "distance"
    graph_type: Literal["mutual", "mutual-inter"] = "mutual"
    normalization_type: Literal[
        "screen", "relative", "spine", "mean_spine", "spine_align", "mean_spine_align", "none"
    ] = "spine_align"

    train_config: TrainingConfig = Field(default_factory=TrainingConfig)
    eval_config: EvalConfig = Field(default_factory=EvalConfig)
    pose_config: PoseEstimationConfig = Field(default_factory=PoseEstimationConfig)
    prep_config: PreprocessConfig = Field(default_factory=PreprocessConfig)
    log_folder: str = "logs"
    dataset: Literal["ntu", "ntu120", "ntu_mutual", "ntu120_mutual", "ut"] = "ntu"

    @field_validator("features", mode="before")
    @classmethod
    def _normalize_features(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        normalized: list[Any] = []
        has_nested = False
        for item in value:
            if isinstance(item, str) and "," in item:
                parts = [p.strip() for p in item.split(",") if p.strip()]
                normalized.append(parts)
                has_nested = True
            elif isinstance(item, list):
                normalized.append(item)
                has_nested = True
            else:
                normalized.append(item)
        if has_nested:
            return [x if isinstance(x, list) else [x] for x in normalized]
        return normalized

    @model_validator(mode="after")
    def _validate_window_invariants(self) -> GeneralConfig:
        if self.window_length % self.samples_per_window != 0:
            raise ValueError(
                f"window_length ({self.window_length}) must be divisible by samples_per_window ({self.samples_per_window})"
            )
        if self.interlace >= self.samples_per_window:
            raise ValueError(
                f"interlace ({self.interlace}) must be strictly less than samples_per_window ({self.samples_per_window})"
            )
        return self

    @property
    def best_model_path(self) -> str:
        return os.path.join(self.log_folder, self.name, "best.pth")

    @classmethod
    def from_yaml(cls, yaml_str: str) -> GeneralConfig:
        raw = yaml.safe_load(yaml_str) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_yaml_file(cls, filepath: str | os.PathLike[str]) -> GeneralConfig:
        path = Path(filepath)
        raw = yaml.safe_load(path.read_text()) or {}
        if "base" in raw:
            base_rel = raw.pop("base")
            base_path = (path.parent / base_rel).resolve()
            base_cfg = cls.from_yaml_file(base_path).model_dump()
            raw = _deep_merge(base_cfg, raw)
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(), sort_keys=False)

    def to_yaml_file(self, filepath: str | os.PathLike[str]) -> None:
        Path(filepath).write_text(self.to_yaml())

    @staticmethod
    def compare(instance1: GeneralConfig, instance2: GeneralConfig) -> list[str]:
        diffs: list[str] = []

        def _diff_dicts(d1: dict[str, Any], d2: dict[str, Any], prefix: str = "") -> None:
            for key in sorted(set(d1.keys()) | set(d2.keys())):
                full_key = f"{prefix}.{key}" if prefix else key
                if full_key in _NON_CRITICAL_PATHS:
                    continue
                v1, v2 = d1.get(key), d2.get(key)
                if v1 != v2:
                    if isinstance(v1, dict) and isinstance(v2, dict):
                        _diff_dicts(v1, v2, full_key)
                    else:
                        diffs.append(f"{full_key}: {v1} != {v2}")

        _diff_dicts(instance1.model_dump(), instance2.model_dump())
        return diffs
