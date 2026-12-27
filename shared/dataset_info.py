from __future__ import annotations

import re
from dataclasses import dataclass, field
from os import path
from typing import Optional


@dataclass
class DatasetInfo:
    set_name: Optional[str] = None
    info: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"set_name": self.set_name, "info": dict(self.info)}

    def to_ntu_filename(self) -> str:
        template = "S{:03d}C{:03d}P{:03d}R{:03d}A{:03d}"
        info_list = [self.info.get(key, 0) for key in ("set", "camera", "person", "replication", "action")]
        return template.format(*info_list)

    def to_ut_filename(self) -> str:
        template = "{}_{}_{}"
        info_list = [self.info.get(key, 0) for key in ("subject", "camera", "action")]
        return template.format(*info_list)

    def to_filename(self) -> str:
        if self.set_name == "ntu":
            return self.to_ntu_filename()
        if self.set_name == "ut":
            return self.to_ut_filename()
        raise ValueError(f"Unsupported set_name: {self.set_name!r}")


def name_to_ntu_data(filepath: str) -> Optional[DatasetInfo]:
    filename = path.split(filepath)[-1]
    match = ntu_name_template.match(filename)
    if match:
        data = {k: int(v) for k, v in match.groupdict().items()}
        return DatasetInfo("ntu", data)
    return None


def name_to_ut_data(filepath: str) -> Optional[DatasetInfo]:
    filename = path.split(filepath)[-1]
    match = ut_name_template.match(filename)
    if match:
        data = {k: int(v) for k, v in match.groupdict().items()}
        return DatasetInfo("ut", data)
    return None


ut_name_template = re.compile(
    r"(?P<subject>[0-9]+)_(?P<camera>[0-9]+)_(?P<action>[0-9]+)\.(?:avi|(?:[^.]+\.)?apskel\.(?:pkl|npz)|skeleton)$"
)

ntu_name_template = re.compile(
    r"[A-Z](?P<set>[0-9]+)[A-Z](?P<camera>[0-9]+)[A-Z](?P<person>[0-9]+)[A-Z](?P<replication>[0-9]+)[A-Z](?P<action>[0-9]+)(?:_rgb)?\.(?:avi|(?:[^.]+\.)?apskel\.(?:pkl|npz)|skeleton)$"
)

name_info_func_map = {
    "ntu": name_to_ntu_data,
    "ut": name_to_ut_data,
}

