from __future__ import annotations

import argparse
import logging


def _run_generate(args: argparse.Namespace) -> None:
    from procedures.generate_alphapose_skeletons import handle_generate
    handle_generate(args)


def _run_preprocess(args: argparse.Namespace) -> None:
    from procedures.preprocess_files import handle_preprocess
    handle_preprocess(args)


def _run_train(args: argparse.Namespace) -> None:
    from procedures.training import handle_training
    handle_training(args)


def _run_eval(args: argparse.Namespace) -> None:
    from procedures.evaluate import handle_eval
    handle_eval(args)


def _run_classify(args: argparse.Namespace) -> None:
    from procedures.single_file_classification import handle_classify
    handle_classify(args)


def _run_visualize(args: argparse.Namespace) -> None:
    from procedures.visualize_skeleton import handle_visualize
    handle_visualize(args)


def _run_estimate(args: argparse.Namespace) -> None:
    from procedures.single_file_pose import handle_pose_estimation
    handle_pose_estimation(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="runner.py", description="Skeleton-based human action classification")
    subparsers = parser.add_subparsers(dest="function", required=True)

    # Generate
    generate_parser = subparsers.add_parser("generate", help="Generate skeletons from videos using AlphaPose.")
    generate_parser.add_argument("config", help="YAML config file for pose estimation.")
    generate_parser.add_argument("input_folder", help="Input folder containing video files.")
    generate_parser.add_argument("output_folder", help="Output folder where generated skeleton files will be saved.")
    generate_parser.set_defaults(func=_run_generate)

    # Preprocessing
    preprocess_parser = subparsers.add_parser("preprocess", help="Preprocess skeleton files into train/test splits.")
    preprocess_parser.add_argument("config", help="YAML config file for preprocessing.")
    preprocess_parser.add_argument(
        "inputs",
        nargs="+",
        help="Input skeleton files or directories. Directories produce dataset splits; files are saved individually.",
    )
    preprocess_parser.add_argument("--processes", type=int, default=-1, help="Number of worker processes.")
    preprocess_parser.add_argument("--save-path", required=True, help="Output directory for preprocessed files.")
    preprocess_parser.set_defaults(func=_run_preprocess)

    # Training
    train_parser = subparsers.add_parser("train", help="Train an action classification model.")
    train_parser.add_argument("config", help="YAML config file for training.")
    train_parser.set_defaults(func=_run_train)

    # Evaluation
    eval_parser = subparsers.add_parser(
        "eval",
        aliases=["evaluate"],
        help="Evaluate a trained model on a preprocessed dataset.",
    )
    eval_parser.add_argument("config", help="YAML config file for evaluation.")
    eval_parser.add_argument("--model", default="", help="Path to model checkpoint matching the config.")
    eval_parser.add_argument("--save-file", default="", help="Path to save evaluation results.")
    eval_parser.set_defaults(func=_run_eval)

    # Classification
    classify_parser = subparsers.add_parser("classify", help="Classify actions in a single video file.")
    classify_parser.add_argument("config", help="YAML config file for classification.")
    classify_parser.add_argument("video_file", help="Path to the video file to classify.")
    classify_parser.add_argument("--model", default="", help="Path to model checkpoint matching the config.")
    classify_parser.add_argument(
        "--method", choices=["mean", "window"], default="window", help="Classification aggregation method."
    )
    classify_parser.add_argument("--save-file", default="", help="Path to save annotated output video.")
    classify_parser.add_argument("--window-save-file", default="", help="Path to save per-window results.")
    classify_parser.add_argument("--interlace", default=None, type=int, help="Override interlace value from config.")
    classify_parser.add_argument(
        "--window-length", default=None, type=int, help="Override window length value from config."
    )
    classify_parser.add_argument(
        "--samples", default=None, type=int, help="Override samples per window value from config."
    )
    classify_parser.set_defaults(func=_run_classify)

    # Visualizer
    visualize_parser = subparsers.add_parser("visualize", help="Overlay skeleton detections onto a video file.")
    visualize_parser.add_argument("skeleton_file", help="Input NTU or AlphaPose skeleton file.")
    visualize_parser.add_argument("video_file", nargs="?", default=None, help="Video file to play with skeletons.")
    visualize_parser.add_argument("--save-file", default="", help="Path to save rendered output video.")
    visualize_parser.add_argument("--draw-bbox", action="store_true", help="Draw detection bounding boxes.")
    visualize_parser.set_defaults(func=_run_visualize)

    # Single-file pose estimation
    estimator = subparsers.add_parser(
        "estimate",
        aliases=["estimation", "estimator"],
        help="Run AlphaPose estimation on a single video file.",
    )
    estimator.add_argument("config", help="YAML config file for pose estimation.")
    estimator.add_argument("video_file", help="Video file to run pose estimation on.")
    estimator.add_argument("--save-video", default="", help="Path to save annotated output video.")
    estimator.add_argument("--save-skeleton", default="", help="Path to save extracted skeleton file.")
    estimator.set_defaults(func=_run_estimate)

    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

