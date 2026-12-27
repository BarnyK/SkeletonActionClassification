from __future__ import annotations

import os
from argparse import Namespace
from typing import Optional

import torch
from torch.utils.data import DataLoader

from datasets.pose_dataset import PoseDataset
from datasets.sampler import Sampler
from preprocessing.normalizations import create_norm_func, setup_norm_func
from procedures.config import GeneralConfig
from procedures.training import build_model, load_model, seed_worker, test_epoch


def evaluate(
    cfg: GeneralConfig,
    model_path: Optional[str] = None,
    out_path: Optional[str] = None,
    test_file: Optional[str] = None,
) -> dict:
    if test_file is None:
        test_file = cfg.eval_config.test_file
    if not model_path:
        model_path = cfg.best_model_path

    device = torch.device(cfg.device)
    state_dict = load_model(model_path, None, None, None, "cpu")
    saved_label_translation = state_dict.get("label_translation") if isinstance(state_dict, dict) else None

    norm_func = create_norm_func(cfg.normalization_type)
    if isinstance(state_dict, dict) and (norm_state_dict := state_dict.get("normalization")):
        setup_norm_func(norm_func, state_dict=norm_state_dict)
    else:
        setup_norm_func(norm_func, train_file=cfg.train_config.train_file)

    test_sampler = Sampler(cfg.window_length, cfg.samples_per_window, True, cfg.eval_config.test_clips_count)
    test_set = PoseDataset(
        test_file,
        cfg.features,
        test_sampler,
        [],
        cfg.symmetry_processing,
        norm_func,
        True,
        copy_pad=cfg.copy_pad,
        label_translation=saved_label_translation,
    )
    num_workers = getattr(cfg.train_config, "num_workers", 4)
    pin_memory = torch.cuda.is_available() and "cuda" in str(cfg.device)
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.eval_config.test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )

    model = build_model(cfg, test_set.num_classes(), test_set.points[0].shape[-1])
    load_model(model_path, model, None, None, "cpu")
    model.to(device)

    loss_func = torch.nn.CrossEntropyLoss()
    mean_loss, top1_accuracy, top5_accuracy, results, labels, real_labels, names = test_epoch(
        model, test_loader, loss_func, device, save_results=True
    )

    for text, value in (("Mean loss", mean_loss), ("Top1 accuracy", top1_accuracy), ("Top5 accuracy", top5_accuracy)):
        print(f"{text + ':':15}{value:10.6f}")

    results_data = {
        "config": cfg.to_yaml(),
        "results": results,
        "labels": labels,
        "real_labels": real_labels,
        "names": names,
        "top1": top1_accuracy,
        "top5": top5_accuracy,
    }
    if out_path:
        torch.save(results_data, out_path)
    return results_data


def handle_eval(args: Namespace) -> bool:
    cfg = GeneralConfig.from_yaml_file(args.config)
    if args.model and not os.path.isfile(args.model):
        print(f"{args.model} does not exist")
        return False
    if args.save_file and not os.path.isdir(os.path.dirname(args.save_file) or "."):
        print(f"Folder for {args.save_file} does not exist")
        return False
    evaluate(cfg, args.model or None, args.save_file or None)
    return True


def evaluate_folder(folder_path: str) -> None:
    files = [
        (root, os.path.join(root, fname))
        for root, _, fnames in os.walk(folder_path)
        for fname in fnames
        if fname == "config.yaml"
    ]
    files = [x for x in files if not os.path.isfile(os.path.join(x[0], "results.pkl"))]
    for i, (root, config_file) in enumerate(files):
        print(f"{i:<4}{len(files):<8}{config_file}")
        cfg = GeneralConfig.from_yaml_file(config_file)
        file_path = os.path.join(root, "results.pkl")
        model_path = os.path.join(root, "best.pth")
        if not os.path.isfile(model_path):
            print(f"{model_path} doesn't exist")
            continue
        evaluate(cfg, model_path, file_path)
