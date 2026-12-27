from shared.dataset_statics import adjusted_actions_maps
from shared.helpers import calculate_interval
from shared.skeletons import ntu_coco
from shared.structs import SkeletonData, FrameData


def __getattr__(name: str):
    if name == "visualize":
        from shared.visualize_skeleton_file import visualize
        return visualize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

