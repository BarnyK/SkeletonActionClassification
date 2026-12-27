from shared.skeletons import coco, ntu, ntu_coco
from shared.skeletons.ntu_coco import from_skeleton_data
from shared.skeletons.spec import SKELETON_REGISTRY, SkeletonSpec, get_skeleton

drawn_limbs_map = {k: list(s.drawn_limbs) for k, s in SKELETON_REGISTRY.items()}
draw_preparation_func_map = {k: s.prepare_draw_keypoints for k, s in SKELETON_REGISTRY.items()}
bones_map = {k: s.bones for k, s in SKELETON_REGISTRY.items()}
angles_map = {k: (s.angles, s.angles_to_zero) for k, s in SKELETON_REGISTRY.items()}
center_pos_map = {k: s.center_position_func for k, s in SKELETON_REGISTRY.items()}
spine_size_func_map = {k: s.spine_size_func for k, s in SKELETON_REGISTRY.items()}
align_func_map = {k: s.alignment_keypoint_func for k, s in SKELETON_REGISTRY.items()}
parts_map = {k: list(s.parts) for k, s in SKELETON_REGISTRY.items()}
