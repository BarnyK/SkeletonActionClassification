from __future__ import annotations

import logging
import os
import random
import re
import shutil
import time
from argparse import Namespace
from datetime import timedelta
from typing import Optional, Union

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.augments import RandomScale
from datasets.pose_dataset import PoseDataset
from datasets.sampler import Sampler
from datasets.transform_wrappers import calculate_channels
from models import create_stgcnpp, create_tpgcn
from preprocessing.normalizations import (
    ScreenNormalization,
    SpineNormalization,
    create_norm_func,
    setup_norm_func,
)
from procedures.config import GeneralConfig
from shared.errors import DifferentConfigException
from shared.helpers import parse_training_log


def seed_worker(worker_id: int) -> None:
    """Ensure every DataLoader worker has an independent NumPy/Python RNG stream."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_model(cfg: GeneralConfig, num_classes: int, in_coord_channels: int) -> torch.nn.Module:
    """Construct an ST-GCN++ or 2P-GCN model without altering network architecture."""
    channels = calculate_channels(cfg.features, in_coord_channels)
    if cfg.model_type == "stgcnpp":
        return create_stgcnpp(num_classes, channels, cfg.skeleton_type)
    if cfg.model_type == "2pgcn":
        return create_tpgcn(
            num_classes,
            len(cfg.features),
            channels,
            cfg.skeleton_type,
            cfg.labeling,
            cfg.graph_type,
        )
    raise ValueError(f"Unsupported model_type: {cfg.model_type!r}")


def _topk_hits(logits: torch.Tensor, labels: torch.Tensor, k: int = 5) -> torch.Tensor:
    k_eff = min(k, logits.size(1))
    topk_idx = torch.topk(logits, k_eff, dim=1).indices
    return (topk_idx == labels.unsqueeze(1)).any(dim=1).sum()


def train_epoch(
    model: torch.nn.Module,
    loss_func: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    use_amp: bool = False,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> tuple[float, float, float]:
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    current_lr = optimizer.param_groups[0]["lr"]

    running_loss = torch.zeros((), device=device)
    top1_count = torch.zeros((), dtype=torch.long, device=device)
    top5_count = torch.zeros((), dtype=torch.long, device=device)
    sample_count = 0

    for x, labels, _ in (tq := tqdm(loader)):
        batch_size = x.shape[0]
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            out: torch.Tensor = model(x)
            loss = loss_func(out, labels)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            running_loss += loss.detach() * batch_size
            top1_count += (out.argmax(dim=1) == labels).sum()
            top5_count += _topk_hits(out, labels, k=5)
            sample_count += batch_size

    mean_loss = float((running_loss / max(1, sample_count)).item())
    top1_accuracy = float(top1_count.item()) / max(1, sample_count)
    top5_accuracy = float(top5_count.item()) / max(1, sample_count)
    tq.set_description(f"Training, LR: {current_lr:.4g} Loss: {mean_loss:.4f} Accuracy: {top1_accuracy:.2%}")
    scheduler.step()
    return mean_loss, top1_accuracy, top5_accuracy


def test_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_func: torch.nn.Module,
    device: torch.device,
    save_results: bool = False,
    use_amp: bool = False,
):
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    running_loss = torch.zeros((), device=device)
    top1_count = torch.zeros((), dtype=torch.long, device=device)
    top5_count = torch.zeros((), dtype=torch.long, device=device)
    sample_count = 0
    results, all_labels, all_real_labels, names = [], [], [], []

    with torch.inference_mode():
        for iter_data in (tq := tqdm(loader)):
            if len(iter_data) == 5:
                x, labels, labels_real, _, dataset_info = iter_data
            else:
                x, labels, labels_real, *_ = iter_data
                dataset_info = ""
            tq.set_description("Testing")

            batch_size, num_samples, *rest = x.shape
            x = x.reshape(batch_size * num_samples, *rest).to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                out: torch.Tensor = model(x)
                out = out.reshape(batch_size, num_samples, -1).mean(dim=1)
                loss = loss_func(out, labels)

            if save_results:
                results.append(out.float().cpu().numpy())
                all_labels.extend(labels.cpu().tolist())
                all_real_labels.extend(labels_real.cpu().tolist())
                names.extend(dataset_info)

            running_loss += loss.detach() * batch_size
            top1_count += (out.argmax(dim=1) == labels).sum()
            top5_count += _topk_hits(out, labels, k=5)
            sample_count += batch_size

    mean_loss = float((running_loss / max(1, sample_count)).item())
    top1_accuracy = float(top1_count.item()) / max(1, sample_count)
    top5_accuracy = float(top5_count.item()) / max(1, sample_count)

    if save_results:
        concat_results = np.concatenate(results, axis=0) if results else np.empty((0,), dtype=np.float32)
        return mean_loss, top1_accuracy, top5_accuracy, concat_results, all_labels, all_real_labels, names
    return mean_loss, top1_accuracy, top5_accuracy


def write_log(logs_path: str, texts: Union[str, list[str]]) -> None:
    with open(os.path.join(logs_path, "training.log"), "a+") as f:
        if isinstance(texts, str):
            f.write(texts + "\n")
        else:
            for text in texts:
                f.write(text + "\n")


def save_model(filename: str, model, optimizer, scheduler, norm_func, label_translation: Optional[dict] = None) -> None:
    data: dict = {
        "net": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }
    if isinstance(norm_func, (SpineNormalization, ScreenNormalization)):
        data["normalization"] = norm_func.state_dict()
    if label_translation is not None:
        data["label_translation"] = label_translation
    torch.save(data, filename)


def load_model(filename: str, model, optimizer, scheduler, device):
    data = torch.load(filename, map_location=device)
    if isinstance(data, dict) and "net" in data:
        if model is not None:
            model.load_state_dict(data["net"])
        if optimizer is not None and "optimizer" in data:
            optimizer.load_state_dict(data["optimizer"])
        if scheduler is not None and "scheduler" in data:
            scheduler.load_state_dict(data["scheduler"])
    else:
        if model is not None:
            model.load_state_dict(data)
    return data


def keep_best_models(logs_path: str, keep_best_n: int) -> None:
    models_dir = os.path.join(logs_path, "models")
    epoch_re = re.compile(r"^epoch_(\d+)\.pth$")
    epoch_models = []
    for fname in os.listdir(models_dir):
        m = epoch_re.match(fname)
        if m:
            epoch_models.append((int(m.group(1)), fname))

    log_file = os.path.join(logs_path, "training.log")
    _, _, eval_stats, _ = parse_training_log(log_file)
    eval_stats = sorted(eval_stats, key=lambda x: x[3], reverse=True)
    best_epoch_ids = [x[0] for x in eval_stats[:keep_best_n]]

    for epoch_id, fname in epoch_models:
        old_file = os.path.join(models_dir, fname)
        if epoch_id not in best_epoch_ids:
            os.remove(old_file)
        else:
            new_file = os.path.join(models_dir, f"{best_epoch_ids.index(epoch_id) + 1}.{fname}")
            os.rename(old_file, new_file)


def _find_latest_epoch_checkpoint(models_folder: str) -> tuple[Optional[str], int]:
    epoch_re = re.compile(r"^epoch_(\d+)\.pth$")
    best_epoch = -1
    best_path: Optional[str] = None
    for fname in os.listdir(models_folder):
        m = epoch_re.match(fname)
        if m:
            ep = int(m.group(1))
            if ep > best_epoch:
                best_epoch = ep
                best_path = os.path.join(models_folder, fname)
    if best_path is None:
        return None, 0
    return best_path, best_epoch + 1


def train_network(cfg: GeneralConfig) -> str:
    t_cfg = cfg.train_config
    e_cfg = cfg.eval_config

    logger = logging.getLogger(cfg.name)
    logger.info("Starting training")
    logger.info(f"Using {cfg.features}")

    start_epoch = 0
    finished = False
    load_file: Optional[str] = None
    logs_path = os.path.join(cfg.log_folder, cfg.name)
    cfg_path = os.path.join(logs_path, "config.yaml")

    if os.path.exists(logs_path) and os.path.isfile(cfg_path):
        existing_cfg = GeneralConfig.from_yaml_file(cfg_path)
        if existing_cfg != cfg:
            diffs = GeneralConfig.compare(existing_cfg, cfg)
            if diffs:
                raise DifferentConfigException(f"Existing config is different to the current one - {', '.join(diffs)}")
        if os.path.exists(cfg.best_model_path):
            finished = True
        models_folder = os.path.join(logs_path, "models")
        if not finished and os.path.isdir(models_folder):
            load_file, start_epoch = _find_latest_epoch_checkpoint(models_folder)

    os.makedirs(os.path.join(logs_path, "models"), exist_ok=True)
    cfg.to_yaml_file(cfg_path)

    if start_epoch >= t_cfg.epochs or finished:
        logger.info("Training completed")
        return cfg_path

    test_loader, train_loader, test_set, train_set, norm_func = create_dataloaders(cfg)

    device = torch.device(cfg.device)
    model = build_model(cfg, train_set.num_classes(), train_set.points[0].shape[-1]).to(device)

    use_amp = getattr(t_cfg, "use_amp", False) and device.type == "cuda"
    use_compile = getattr(t_cfg, "use_compile", False)
    if use_compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    loss_func = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=t_cfg.sgd_lr,
        momentum=t_cfg.sgd_momentum,
        weight_decay=t_cfg.sgd_weight_decay,
        nesterov=t_cfg.sgd_nesterov,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=t_cfg.epochs, eta_min=t_cfg.cosine_shed_eta_min)

    if load_file is not None:
        state_dict = load_model(load_file, model, optimizer, scheduler, device)
        if norm_state_dict := state_dict.get("normalization"):
            setup_norm_func(norm_func, state_dict=norm_state_dict)
        else:
            setup_norm_func(norm_func, train_file=cfg.train_config.train_file)
    else:
        setup_norm_func(norm_func, train_file=cfg.train_config.train_file)

    start_time = time.perf_counter()
    all_eval_stats: list[tuple[int, float, float, float]] = []
    log_file = os.path.join(logs_path, "training.log")
    if os.path.isfile(log_file):
        _, _, prev_eval, _ = parse_training_log(log_file)
        all_eval_stats.extend((ep, loss_v, top1_v, top5_v) for ep, _, loss_v, top1_v, top5_v in prev_eval)

    for epoch in range(start_epoch, t_cfg.epochs):
        log_queue: list[str] = []
        logger.info(f"Current epoch: {epoch + 1}/{t_cfg.epochs}")
        train_start = time.perf_counter()
        training_stats = train_epoch(model, loss_func, train_loader, optimizer, scheduler, device, use_amp, scaler)
        train_elapsed = time.perf_counter() - train_start

        log_queue.append(f"[{epoch}] - training stats - {','.join(str(x) for x in training_stats)}")
        log_queue.append(f"[{epoch}] - training time - {timedelta(seconds=train_elapsed)}")

        if (epoch + 1) % e_cfg.eval_interval == 0 or t_cfg.epochs - epoch - 1 < e_cfg.eval_last_n:
            eval_start = time.perf_counter()
            eval_stats = test_epoch(model, test_loader, loss_func, device, use_amp=use_amp)
            eval_elapsed = time.perf_counter() - eval_start
            all_eval_stats.append((epoch, *eval_stats))
            logger.info(f"Top1 accuracy: {eval_stats[1]:.2%}")
            logger.info(f"Top5 accuracy: {eval_stats[2]:.2%}")
            logger.info(f"Mean loss: {eval_stats[0]:.4f}")

            log_queue.append(f"[{epoch}] - eval stats - {','.join(str(x) for x in eval_stats)}")
            log_queue.append(f"[{epoch}] - eval time - {timedelta(seconds=eval_elapsed)}")

        model_path = os.path.join(logs_path, "models", f"epoch_{epoch}.pth")
        save_model(model_path, model, optimizer, scheduler, norm_func, label_translation=train_set.label_translation)
        write_log(logs_path, log_queue)

        elapsed_total = time.perf_counter() - start_time
        remaining = (elapsed_total / (epoch - start_epoch + 1)) * (t_cfg.epochs - (epoch + 1))
        logger.info(f"Estimated remaining time: {timedelta(seconds=remaining)}")

    total_time = time.perf_counter() - start_time
    if all_eval_stats:
        best_eval_epoch = max(all_eval_stats, key=lambda x: x[2])
        logger.info(f"Best top1 accuracy {best_eval_epoch[2]:.2%} at epoch {best_eval_epoch[0]}")
        write_log(logs_path, f"Top1 accuracy {best_eval_epoch[2]:.2%} at epoch {best_eval_epoch[0]}")
        best_epoch_file = os.path.join(logs_path, "models", f"epoch_{best_eval_epoch[0]}.pth")
        if os.path.isfile(best_epoch_file):
            shutil.copy(best_epoch_file, cfg.best_model_path)
    logger.info(f"Training took {timedelta(seconds=total_time)}")
    logger.info("Training completed")
    keep_best_models(logs_path, cfg.train_config.keep_best_n)
    return cfg_path


def create_dataloaders(cfg: GeneralConfig):
    augments = []
    if cfg.train_config.use_scale_augment:
        augments.append(RandomScale(cfg.train_config.scale_value))

    norm_func = create_norm_func(cfg.normalization_type)
    num_workers = getattr(cfg.train_config, "num_workers", 4)
    pin_memory = torch.cuda.is_available() and "cuda" in str(cfg.device)
    persistent = num_workers > 0

    train_sampler = Sampler(cfg.window_length, cfg.samples_per_window)
    train_set = PoseDataset(
        cfg.train_config.train_file,
        cfg.features,
        train_sampler,
        augments,
        cfg.symmetry_processing,
        norm_func,
        False,
        cfg.copy_pad,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train_config.train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )

    test_sampler = Sampler(cfg.window_length, cfg.samples_per_window, True, cfg.eval_config.test_clips_count)
    test_set = PoseDataset(
        cfg.eval_config.test_file,
        cfg.features,
        test_sampler,
        [],
        cfg.symmetry_processing,
        norm_func,
        False,
        cfg.copy_pad,
        label_translation=train_set.label_translation,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.eval_config.test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )
    return test_loader, train_loader, test_set, train_set, norm_func


def handle_training(args: Namespace) -> None:
    cfg = GeneralConfig.from_yaml_file(args.config)
    train_network(cfg)
