from __future__ import annotations

from typing import AbstractSet

from shared.dataset_statics.ntu_splits import generic_split_factory

UT_ACTIONS = frozenset(range(6))


def ut_split_factory(param_key: str, train_set: AbstractSet[int]):
    return generic_split_factory(UT_ACTIONS, param_key, train_set)


ut_whole_train = ut_split_factory("action", UT_ACTIONS)
ut_whole_test = ut_split_factory("subject", frozenset())
