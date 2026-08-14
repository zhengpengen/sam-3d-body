# Copyright (c) Meta Platforms, Inc. and affiliates.

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class HumanDetector:
    def __init__(self, name="vitdet", device="cuda", prompt="person", **kwargs):
        self.device = device
        self.prompt = prompt

        if name == "vitdet":
            print("########### Using human detector: ViTDet...")
            self.detector = load_detectron2_vitdet(**kwargs)
            self.detector_func = run_detectron2_vitdet

            self.detector = self.detector.to(self.device)
            self.detector.eval()
        elif name == "sam3":
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            shared_model = kwargs.get("shared_model")
            self.detector = (
                shared_model if shared_model is not None else build_sam3_image_model()
            )
            self.processor = Sam3Processor(self.detector)
            self.detector_func = lambda detector, img, **kwargs: self.sam3_run(
                img, **kwargs
            )
        else:
            raise NotImplementedError

        self.last_detection_metadata = []
        self.last_rejected_detections = []
        
    _sam3_debug_frame_counter = 0

    def sam3_run(
        self,
        img,
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        raw_box_validator=None,
        box_scale: float = 1.2,
        **kwargs,
    ):
        # switch bgr to rgb 
        img = img[:, :, ::-1].copy()
        
        height, width = img.shape[:2]
        img = Image.fromarray(img.astype('uint8'), 'RGB')
        inference_state = kwargs.pop("inference_state", None)
        # Recreate the lightweight processor so its confidence threshold is
        # local to this invocation. Multiple prompts may share one image state.
        from sam3.model.sam3_image_processor import Sam3Processor
        processor = Sam3Processor(self.detector, confidence_threshold=bbox_thr)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            if inference_state is None:
                inference_state = processor.set_image(img)
            # Prompt the model with text
            output = processor.set_text_prompt(state=inference_state, prompt=self.prompt)

        # Sam3Processor has already applied bbox_thr. Keep its boxes/scores as
        # authoritative; masks are diagnostic-only and must never truncate the
        # detection stream if an upstream version returns a different count.
        masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

        if len(boxes) != len(scores):
            raise RuntimeError(
                "SAM3 returned misaligned boxes and scores: "
                f"{len(boxes)} boxes versus {len(scores)} scores"
            )

        original_detector_indices = list(range(len(boxes)))
        if len(masks):
            mask_areas = (
                masks.reshape(len(masks), -1)
                .count_nonzero(dim=1)
                .detach()
                .cpu()
                .tolist()
            )
        else:
            mask_areas = []
        boxes = boxes.detach().float().cpu().numpy()
        scores = scores.detach().float().cpu().numpy()

        self.last_detection_metadata = []
        self.last_rejected_detections = []
        
        if len(boxes) == 0:
            return np.empty((0, 4), dtype=np.float64)
        
        # resize the box with a scale factor 1.2
        scale = float(box_scale)
        enlarged_boxes = []
        accepted_metadata = []
        for detector_index, box, score in zip(
            original_detector_indices, boxes, scores
        ):
            mask_area = (
                int(mask_areas[detector_index])
                if detector_index < len(mask_areas)
                else None
            )
            accepted = True
            reasons, metrics = [], {}
            if raw_box_validator is not None:
                accepted, reasons, metrics = raw_box_validator(box, width, height)

            base_metadata = {
                "detector_index": int(detector_index),
                "detector_score": float(score),
                "raw_bbox": np.asarray(box, dtype=np.float64).tolist(),
                "expanded_bbox": None,
                "mask_area_px": mask_area,
                "geometry_metrics": metrics,
            }
            if not accepted:
                self.last_rejected_detections.append(
                    {**base_metadata, "stage": "raw_geometry", "reasons": list(reasons)}
                )
                continue

            x1, y1, x2, y2 = box
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = (x2 - x1) * scale
            h = (y2 - y1) * scale
            new_x1 = np.clip(cx - w / 2, 0, width)
            new_y1 = np.clip(cy - h / 2, 0, height)
            new_x2 = np.clip(cx + w / 2, 0, width)
            new_y2 = np.clip(cy + h / 2, 0, height)
            expanded_box = [new_x1, new_y1, new_x2, new_y2]
            enlarged_boxes.append(expanded_box)
            accepted_metadata.append(
                {**base_metadata, "expanded_bbox": [float(v) for v in expanded_box]}
            )

        self.last_detection_metadata = accepted_metadata
        if not enlarged_boxes:
            return np.empty((0, 4), dtype=np.float64)
        return np.asarray(enlarged_boxes, dtype=np.float64)

    def run_human_detection(self, img, **kwargs):
        return self.detector_func(self.detector, img, **kwargs)

    def detect(self, img, **kwargs):
        """Generic alias for run_human_detection to support other objects like scooters/bikes."""
        return self.run_human_detection(img, **kwargs)

    def __call__(self, img, **kwargs):
        """Allows calling the detector object directly."""
        return self.detect(img, **kwargs)


def load_detectron2_vitdet(path=""):
    """
    Load vitdet detector similar to 4D-Humans demo.py approach.
    Checkpoint is automatically downloaded from the hardcoded URL.
    """
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import instantiate, LazyConfig

    # Get config file from tools directory (same folder as this file)
    cfg_path = Path(__file__).parent / "cascade_mask_rcnn_vitdet_h_75ep.py"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found at {cfg_path}. "
            "Make sure cascade_mask_rcnn_vitdet_h_75ep.py exists in the tools directory."
        )

    detectron2_cfg = LazyConfig.load(str(cfg_path))
    detectron2_cfg.train.init_checkpoint = (
        "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
        if path == ""
        else os.path.join(path, "model_final_f05665.pkl")
    )
    for i in range(3):
        detectron2_cfg.model.roi_heads.box_predictors[i].test_score_thresh = 0.25
    detector = instantiate(detectron2_cfg.model)
    checkpointer = DetectionCheckpointer(detector)
    checkpointer.load(detectron2_cfg.train.init_checkpoint)

    detector.eval()
    return detector


def run_detectron2_vitdet(
    detector,
    img,
    det_cat_id: int = 0,
    bbox_thr: float = 0.5,
    nms_thr: float = 0.3,
    default_to_full_image: bool = True,
):
    import detectron2.data.transforms as T

    height, width = img.shape[:2]

    IMAGE_SIZE = 1024
    transforms = T.ResizeShortestEdge(short_edge_length=IMAGE_SIZE, max_size=IMAGE_SIZE)
    img_transformed = transforms(T.AugInput(img)).apply_image(img)
    img_transformed = torch.as_tensor(
        img_transformed.astype("float32").transpose(2, 0, 1)
    )
    inputs = {"image": img_transformed, "height": height, "width": width}

    with torch.no_grad():
        det_out = detector([inputs])

    det_instances = det_out[0]["instances"]
    valid_idx = (det_instances.pred_classes == det_cat_id) & (
        det_instances.scores > bbox_thr
    )
    if valid_idx.sum() == 0 and default_to_full_image:
        boxes = np.array([0, 0, width, height]).reshape(1, 4)
    else:
        boxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()

    # Sort boxes to keep a consistent output order
    sorted_indices = np.lexsort(
        (boxes[:, 3], boxes[:, 2], boxes[:, 1], boxes[:, 0])
    )  # shape: [len(boxes),]
    boxes = boxes[sorted_indices]
    return boxes
