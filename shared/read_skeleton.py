from shared.structs import SkeletonData


def read_skeleton(filename: str) -> SkeletonData:
    if filename.endswith((".apskel.pkl", ".apskel.npz")):
        return SkeletonData.load(filename)
    if filename.endswith(".skeleton"):
        from pose_estimation.ntu_loader import read_file as read_ntu
        return read_ntu(filename)
    raise ValueError(f"Unsupported skeleton file format: {filename!r}")

