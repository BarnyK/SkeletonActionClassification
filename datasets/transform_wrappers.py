from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Type, Union

import numpy as np

import preprocessing.feature_extraction as fe


class PoseTransform(ABC):
    name: str
    skeleton_type: str
    requires: list[Type[PoseTransform]]

    def __init__(self, skeleton_type: str, *args, **kwargs):
        self.skeleton_type = skeleton_type

    def _require(self, features: dict[str, np.ndarray], key: str) -> np.ndarray:
        val = features.get(key)
        if val is None:
            raise KeyError(f"{key!r} feature must be calculated before {self.name!r}")
        return val

    @abstractmethod
    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        ...

    @staticmethod
    def calculate_channels(in_chan: int) -> int:
        return in_chan


class Joints(PoseTransform):
    name = "joints"
    requires = []

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        self._require(features, FeatureNames.JOINTS)
        return features


class ToBones(PoseTransform):
    name = "bones"
    requires = [Joints]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        joints = self._require(features, FeatureNames.JOINTS)
        features[self.name] = fe.joints_to_bones(joints, self.skeleton_type)
        return features


class ToJointMotion(PoseTransform):
    name = "joint_motion"
    requires = [Joints]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        joints = self._require(features, FeatureNames.JOINTS)
        features[self.name] = fe.to_motion(joints)
        return features


class ToBoneMotion(PoseTransform):
    name = "bone_motion"
    requires = [ToBones]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        bones = self._require(features, FeatureNames.BONES)
        features[self.name] = fe.to_motion(bones)
        return features


class ToJointAccel(PoseTransform):
    name = "joint_accel"
    requires = [Joints]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        joints = self._require(features, FeatureNames.JOINTS)
        features[self.name] = fe.to_accel(joints)
        return features


class ToBoneAccel(PoseTransform):
    name = "bone_accel"
    requires = [ToBones]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        bones = self._require(features, FeatureNames.BONES)
        features[self.name] = fe.to_accel(bones)
        return features


class ToBoneAngles(PoseTransform):
    name = "bone_angles"
    requires = [ToBones]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        bones = self._require(features, FeatureNames.BONES)
        features[self.name] = fe.bone_angles(bones)
        return features


class ToAngles(PoseTransform):
    name = "angles"
    requires = [Joints]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        joints = self._require(features, FeatureNames.JOINTS)
        features[self.name] = fe.to_angles(joints, self.skeleton_type)
        return features

    @staticmethod
    def calculate_channels(in_chan: int) -> int:
        return 1


class ToAnglesMotion(PoseTransform):
    name = "angles_motion"
    requires = [ToAngles]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        angles = self._require(features, FeatureNames.ANGLES)
        features[self.name] = fe.to_motion(angles)
        return features

    @staticmethod
    def calculate_channels(in_chan: int) -> int:
        return 1


class ToRelativeJoints(PoseTransform):
    name = "joints_relative"
    requires = [Joints]

    def __call__(self, features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        joints = self._require(features, FeatureNames.JOINTS)
        features[self.name] = fe.relative_joints(joints, self.skeleton_type)
        return features


class FeatureNames:
    JOINTS = Joints.name
    BONES = ToBones.name
    JOINT_MOTION = ToJointMotion.name
    BONE_MOTION = ToBoneMotion.name
    JOINT_ACCEL = ToJointAccel.name
    BONE_ACCEL = ToBoneAccel.name
    BONE_ANGLES = ToBoneAngles.name
    ANGLES = ToAngles.name
    ANGLES_MOTION = ToAnglesMotion.name
    JOINT_RELATIVE = ToRelativeJoints.name


TransformsList: list[Type[PoseTransform]] = [
    Joints,
    ToJointMotion,
    ToAngles,
    ToRelativeJoints,
    ToJointAccel,
    ToBones,
    ToBoneMotion,
    ToBoneAngles,
    ToBoneAccel,
    ToAnglesMotion,
]

TransformsNameList = [t.name for t in TransformsList]

TransformsDict: dict[str, Type[PoseTransform]] = {t.name: t for t in TransformsList}


def calculate_channels(features: Union[list[str], list[list[str]]], input_chan: int) -> int:
    if not features:
        raise ValueError("features list cannot be empty")
    if isinstance(features[0], list):
        branch_sums = [
            sum(TransformsDict[feat].calculate_channels(input_chan) for feat in branch)
            for branch in features
        ]
        if len(set(branch_sums)) != 1:
            raise ValueError(f"All branches must produce the same channel count, got {branch_sums}")
        return branch_sums[0]
    return sum(TransformsDict[feat].calculate_channels(input_chan) for feat in features)
