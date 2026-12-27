from __future__ import annotations

from queue import Queue
from threading import Thread

import torch
from alphapose.utils.transforms import heatmap_to_coord_simple
from easydict import EasyDict

from pose_estimation import DetectionLoader
from shared.structs import Body


def pose_worker(
    pose_model,
    det_loader: DetectionLoader,
    pose_queue: Queue,
    opts: EasyDict,
    batch_size: int = 5,
) -> None:
    """Run AlphaPose inference on batches from DetectionLoader and push Body lists to pose_queue."""
    try:
        with torch.inference_mode():
            while True:
                inps, orig_img, boxes, scores, cropped_boxes = det_loader.read()
                if orig_img is None:
                    break
                if boxes is None or boxes.nelement() == 0:
                    pose_queue.put([])
                    continue

                inps = inps.to(opts.device, non_blocking=True)
                datalen = inps.size(0)
                num_batches = (datalen + batch_size - 1) // batch_size
                hm_chunks = [
                    pose_model(inps[j * batch_size : min((j + 1) * batch_size, datalen)])
                    for j in range(num_batches)
                ]
                # Single GPU -> CPU transfer for the whole frame batch instead of per-body syncs
                hm = torch.cat(hm_chunks, dim=0).cpu()

                hm_size = [hm.size(2), hm.size(3)]
                bodies = []
                for j in range(hm.size(0)):
                    bbox = cropped_boxes[j].tolist()
                    pose_coord, pose_score = heatmap_to_coord_simple(
                        hm[j], bbox, hm_shape=hm_size, norm_type=None
                    )
                    bodies.append(Body(pose_coord, pose_score, boxes[j], scores[j]))
                pose_queue.put(bodies)
    finally:
        pose_queue.put(None)


def run_pose_worker(
    pose_model,
    det_loader: DetectionLoader,
    opts: EasyDict,
    batch_size: int = 5,
    queue_size: int = 64,
) -> tuple[Queue, Thread]:
    pose_queue: Queue = Queue(queue_size)
    pose_worker_thread = Thread(
        target=pose_worker,
        args=(pose_model, det_loader, pose_queue, opts, batch_size),
        daemon=True,
    )
    pose_worker_thread.start()
    return pose_queue, pose_worker_thread
