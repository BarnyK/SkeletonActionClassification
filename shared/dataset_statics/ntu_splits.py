from __future__ import annotations

from typing import AbstractSet, Any, Sequence

from shared.helpers import tuple_list_to_dict

NTU_ACTIONS = frozenset(range(1, 61))
NTU120_ACTIONS = frozenset(range(1, 121))
MUTUAL_ACTIONS = frozenset(list(range(50, 61)) + list(range(106, 121)))

XSUB = frozenset({
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
    38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
    80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
})
XVIEW = frozenset({2, 3})
XSET = frozenset(range(2, 33, 2))


def generic_split_factory(action_set: AbstractSet[int], param_key: str, train_set: AbstractSet[int]):
    def split(data: Sequence[tuple[Any, ...]]):
        keys = ["action", "dataset_info", "poseXY", "poseConf"]
        train_rows = []
        test_rows = []
        for dataset_info, pose_xy, pose_conf, *_ in data:
            action_id = dataset_info.info["action"]
            if action_id not in action_set:
                continue
            param_id = dataset_info.info[param_key]
            row = (action_id, dataset_info.to_filename(), pose_xy, pose_conf)
            if param_id in train_set:
                train_rows.append(row)
            else:
                test_rows.append(row)

        skeleton_type = data[0][3] if data else None
        im_shape = data[0][4] if data else None

        train_split = tuple_list_to_dict(train_rows, keys)
        train_split["skeleton_type"] = skeleton_type
        train_split["im_shape"] = im_shape

        test_split = tuple_list_to_dict(test_rows, keys)
        test_split["skeleton_type"] = skeleton_type
        test_split["im_shape"] = im_shape
        return train_split, test_split

    return split


def ntu_split_factory(ntu_ver: int, param_key: str, train_set: AbstractSet[int], mutual: bool = False):
    if ntu_ver == 60:
        action_set = NTU_ACTIONS
    elif ntu_ver == 120:
        action_set = NTU120_ACTIONS
    else:
        raise ValueError(f"ntu_ver must be 60 or 120, got {ntu_ver}")
    if mutual:
        action_set = action_set & MUTUAL_ACTIONS
    return generic_split_factory(action_set, param_key, train_set)


ntu_xsub_split = ntu_split_factory(60, "person", XSUB)
ntu_xview_split = ntu_split_factory(60, "camera", XVIEW)
ntu120_xset_split = ntu_split_factory(120, "set", XSET)
ntu120_xsub_split = ntu_split_factory(120, "person", XSUB)

ntu_mutual_xsub_split = ntu_split_factory(60, "person", XSUB, True)
ntu_mutual_xview_split = ntu_split_factory(60, "camera", XVIEW, True)
ntu120_mutual_xset_split = ntu_split_factory(120, "set", XSET, True)
ntu120_mutual_xsub_split = ntu_split_factory(120, "person", XSUB, True)

ntu_whole_train = ntu_split_factory(60, "action", NTU_ACTIONS)
ntu_whole_test = ntu_split_factory(60, "person", frozenset())
ntu120_whole_train = ntu_split_factory(120, "action", NTU120_ACTIONS)
ntu120_whole_test = ntu_split_factory(120, "person", frozenset())
