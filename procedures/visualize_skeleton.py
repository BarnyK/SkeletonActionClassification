from __future__ import annotations

import os.path
from argparse import Namespace
from typing import Optional

from shared.read_skeleton import read_skeleton
from shared.visualize_skeleton_file import visualize


def visualize_skeleton(
    skeleton_file: str,
    video_file: Optional[str] = None,
    window_name: str = "visualization",
    save_file: str = "",
    **kwargs,
) -> None:
    data = read_skeleton(skeleton_file)
    if not video_file:
        video_file = data.video_file
    if not video_file:
        raise ValueError("Video file not found")
    visualize(data, video_file, 1000 // 30, window_name=window_name, save_file=save_file, **kwargs)


def handle_visualize(args: Namespace) -> bool:
    if not os.path.isfile(args.skeleton_file):
        print(f"{args.skeleton_file} does not exist")
        return False
    if args.video_file and not os.path.isfile(args.video_file):
        print(f"{args.video_file} does not exist")
        return False
    if args.save_file and not os.path.isdir(os.path.dirname(args.save_file) or "."):
        print(f"Folder for {args.save_file} does not exist")
        return False
    visualize_skeleton(args.skeleton_file, args.video_file, save_file=args.save_file, draw_bbox=args.draw_bbox)
    return True
