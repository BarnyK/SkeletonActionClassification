from __future__ import annotations

import os
import queue
from queue import Queue
from threading import Thread

import cv2
import numpy as np
import torch
from alphapose.utils.transforms import im_to_torch

from shared.video import every_nth_frame  # re-exported for backward compatibility

_IMAGENET_MEAN = (0.406, 0.457, 0.480)


class DetectionLoader:
    def __init__(
        self,
        input_source,
        detector,
        cfg,
        opt,
        mode: str = "video",
        batch_size: int = 1,
        queue_size: int = 128,
        frame_interval: int = 1,
    ):
        self.cfg = cfg
        self.opt = opt
        self.mode = mode
        self.device = opt.device
        self.frame_interval = max(1, int(frame_interval))

        if mode == "image":
            self.img_dir = opt.inputpath
            self.imglist = [
                os.path.join(self.img_dir, im_name.rstrip("\n").rstrip("\r"))
                for im_name in input_source
            ]
            self.datalen = len(input_source)
        elif mode == "video":
            stream = cv2.VideoCapture(input_source)
            if not stream.isOpened():
                raise RuntimeError(f"Cannot capture video source: {input_source!r}")
            self.path = input_source
            self.datalen = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fourcc = int(stream.get(cv2.CAP_PROP_FOURCC))
            self.fps = stream.get(cv2.CAP_PROP_FPS)
            self.frameSize = (
                int(stream.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(stream.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            self.videoinfo = {
                "fourcc": self.fourcc,
                "fps": self.fps,
                "frameSize": self.frameSize,
            }
            stream.release()
        else:
            raise ValueError(f"Unsupported DetectionLoader mode: {mode!r}")

        self.datalen = self.datalen // self.frame_interval
        self.detector = detector
        self.batchSize = batch_size
        self.num_batches = (self.datalen + batch_size - 1) // batch_size

        self._input_size = cfg.DATA_PRESET.IMAGE_SIZE
        self._output_size = cfg.DATA_PRESET.HEATMAP_SIZE
        self._sigma = cfg.DATA_PRESET.SIGMA

        self._stopped = False
        self.image_queue: Queue = Queue(maxsize=queue_size)
        self.det_queue: Queue = Queue(maxsize=10 * queue_size)
        self.pose_queue: Queue = Queue(maxsize=10 * queue_size)

    def start_worker(self, target) -> Thread:
        worker = Thread(target=target, daemon=True)
        worker.start()
        return worker

    def start(self) -> list[Thread]:
        if self.mode == "image":
            preprocess_worker = self.start_worker(self.image_preprocess)
        elif self.mode == "video":
            preprocess_worker = self.start_worker(self.frame_preprocess)
        else:
            raise ValueError(f"mode {self.mode!r} is not supported")

        detection_worker = self.start_worker(self.image_detection)
        postprocess_worker = self.start_worker(self.image_postprocess)
        return [preprocess_worker, detection_worker, postprocess_worker]

    def stop(self) -> None:
        self.clear_queues()

    def terminate(self) -> None:
        self._stopped = True
        self.stop()

    def clear_queues(self) -> None:
        self.clear(self.image_queue)
        self.clear(self.det_queue)
        self.clear(self.pose_queue)

    def clear(self, q: Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def wait_and_put(self, q: Queue, item) -> None:
        q.put(item)

    def wait_and_get(self, q: Queue, name: str = ""):
        return q.get()

    def image_preprocess(self) -> None:
        try:
            for i in range(self.num_batches):
                imgs, orig_imgs, im_names, im_dim_list = [], [], [], []
                for k in range(i * self.batchSize, min((i + 1) * self.batchSize, self.datalen)):
                    if self.stopped:
                        return
                    im_name_k = self.imglist[k]
                    img_k = self.detector.image_preprocess(im_name_k)
                    if isinstance(img_k, np.ndarray):
                        img_k = torch.from_numpy(img_k)
                    if img_k.dim() == 3:
                        img_k = img_k.unsqueeze(0)
                    orig_img_k = cv2.cvtColor(cv2.imread(im_name_k), cv2.COLOR_BGR2RGB)
                    imgs.append(img_k)
                    orig_imgs.append(orig_img_k)
                    im_names.append(os.path.basename(im_name_k))
                    im_dim_list.append((orig_img_k.shape[1], orig_img_k.shape[0]))

                if imgs:
                    with torch.inference_mode():
                        batch_imgs = torch.cat(imgs)
                        batch_dims = torch.FloatTensor(im_dim_list).repeat(1, 2)
                    self.wait_and_put(self.image_queue, (batch_imgs, orig_imgs, im_names, batch_dims))
        finally:
            self.wait_and_put(self.image_queue, (None, None, None, None))

    def frame_preprocess(self) -> None:
        stream = cv2.VideoCapture(self.path)
        if not stream.isOpened():
            self.wait_and_put(self.image_queue, (None, None, None, None))
            raise RuntimeError(f"Cannot capture video source: {self.path!r}")

        wrapped_stream = every_nth_frame(stream, self.frame_interval)
        frame_idx = 0
        try:
            while not self.stopped:
                imgs, orig_imgs, im_names, im_dim_list = [], [], [], []
                eof = False
                for _ in range(self.batchSize):
                    grabbed, frame = next(wrapped_stream, (False, None))
                    if not grabbed or self.stopped:
                        eof = True
                        break
                    img_k = self.detector.image_preprocess(frame)
                    if isinstance(img_k, np.ndarray):
                        img_k = torch.from_numpy(img_k)
                    if img_k.dim() == 3:
                        img_k = img_k.unsqueeze(0)

                    imgs.append(img_k)
                    orig_imgs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    im_names.append(f"{frame_idx}.jpg")
                    im_dim_list.append((frame.shape[1], frame.shape[0]))
                    frame_idx += 1

                if imgs:
                    with torch.inference_mode():
                        batch_imgs = torch.cat(imgs)
                        batch_dims = torch.FloatTensor(im_dim_list).repeat(1, 2)
                    self.wait_and_put(self.image_queue, (batch_imgs, orig_imgs, im_names, batch_dims))
                if eof:
                    break
        finally:
            stream.release()
            self.wait_and_put(self.image_queue, (None, None, None, None))

    def image_detection(self) -> None:
        try:
            while True:
                imgs, orig_imgs, im_names, im_dim_list = self.wait_and_get(self.image_queue, "image")
                if imgs is None or self.stopped:
                    return

                with torch.inference_mode():
                    pad_count = self.batchSize - len(imgs)
                    if pad_count > 0:
                        imgs = torch.cat((imgs, imgs[:1].repeat(pad_count, 1, 1, 1)), dim=0)
                        im_dim_list = torch.cat((im_dim_list, im_dim_list[:1].repeat(pad_count, 1)), dim=0)

                    dets = self.detector.images_detection(imgs, im_dim_list)
                    if isinstance(dets, int) or dets.shape[0] == 0:
                        for orig_img in orig_imgs:
                            self.wait_and_put(self.det_queue, (orig_img, None, None, None, None))
                        continue
                    if isinstance(dets, np.ndarray):
                        dets = torch.from_numpy(dets)
                    dets = dets.cpu()
                    boxes = dets[:, 1:5]
                    scores = dets[:, 5:6]
                    ids = dets[:, 6:7] if self.opt.tracking else torch.zeros(scores.shape)

                for k, orig_img in enumerate(orig_imgs):
                    mask_k = dets[:, 0] == k
                    boxes_k = boxes[mask_k]
                    if boxes_k.shape[0] == 0:
                        self.wait_and_put(self.det_queue, (orig_img, None, None, None, None))
                        continue
                    inps = torch.zeros(boxes_k.size(0), 3, *self._input_size)
                    self.wait_and_put(self.det_queue, (orig_img, boxes_k, scores[mask_k], ids[mask_k], inps))
        finally:
            self.wait_and_put(self.det_queue, (None, None, None, None, None))

    def image_postprocess(self) -> None:
        try:
            with torch.inference_mode():
                while True:
                    orig_img, boxes, scores, ids, inps = self.wait_and_get(self.det_queue, "det")
                    if orig_img is None or self.stopped:
                        return
                    if boxes is None or boxes.nelement() == 0:
                        self.wait_and_put(self.pose_queue, (None, orig_img, boxes, scores, None))
                        continue

                    cropped_boxes = torch.zeros(boxes.size(0), 4)
                    for box_idx, box in enumerate(boxes):
                        inps[box_idx], cropped_box = self.test_transform_mine(orig_img, box)
                        cropped_boxes[box_idx] = torch.FloatTensor(cropped_box)

                    self.wait_and_put(self.pose_queue, (inps, orig_img, boxes, scores, cropped_boxes))
        finally:
            self.wait_and_put(self.pose_queue, (None, None, None, None, None))

    def read(self):
        return self.wait_and_get(self.pose_queue, "pose")

    @property
    def stopped(self) -> bool:
        return self._stopped

    @property
    def length(self) -> int:
        return self.datalen

    def test_transform_mine(self, src: np.ndarray, bbox, interp: int = cv2.INTER_LINEAR):
        """Crop, pad, resize, and normalize a detected person bounding box."""
        inp_h, inp_w = self._input_size
        xmin, ymin, xmax, ymax = bbox

        xmin2, ymin2, xmax2, ymax2 = calc_new_box(xmin, ymin, xmax - xmin, ymax - ymin, inp_w / inp_h)
        xmin2, ymin2, xmax2, ymax2 = int(xmin2), int(ymin2), int(xmax2), int(ymax2)
        xmax2 = max(xmax2, xmin2 + 1)
        ymax2 = max(ymax2, ymin2 + 1)

        y0, y1 = max(0, ymin2), min(src.shape[0], ymax2)
        x0, x1 = max(0, xmin2), min(src.shape[1], xmax2)
        if y1 <= y0 or x1 <= x0:
            padded_image = np.zeros((inp_h, inp_w, src.shape[2]), dtype=src.dtype)
        else:
            cropped_image = src[y0:y1, x0:x1, :]
            pad_top = max(-ymin2, 0)
            pad_bottom = max(ymax2 - src.shape[0], 0)
            pad_left = max(-xmin2, 0)
            pad_right = max(xmax2 - src.shape[1], 0)
            padded_image = np.pad(
                cropped_image,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
            )

        img = cv2.resize(padded_image, (inp_w, inp_h), interpolation=interp)
        img2 = im_to_torch(img)
        img2[0].add_(-_IMAGENET_MEAN[0])
        img2[1].add_(-_IMAGENET_MEAN[1])
        img2[2].add_(-_IMAGENET_MEAN[2])
        return img2, [xmin2, ymin2, xmax2, ymax2]


def calc_new_box(xmin: float, ymin: float, w: float, h: float, aspect: float) -> list[float]:
    """Expand bounding box to match target aspect ratio with context margin."""
    if w > aspect * h:
        return [
            xmin - 0.125 * w,
            ymin + 0.5 * h - 0.625 * w / aspect,
            xmin + 1.125 * w,
            ymin + 0.5 * h + 0.625 * w / aspect,
        ]
    return [
        xmin + 0.5 * w - 0.625 * h * aspect,
        ymin - 0.125 * h,
        xmin + 0.5 * w + 0.625 * h * aspect,
        ymin + 1.125 * h,
    ]
