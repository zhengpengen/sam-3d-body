# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
import numpy as np
from PIL import Image


class HumanSegmentor:
    def __init__(self, name="sam2", device="cuda", **kwargs):
        self.device = device

        if name == "sam2":
            print("########### Using human segmentor: SAM2...")
            self.sam = load_sam2(device, **kwargs)
            self.sam_func = run_sam2
        elif name == "sam3":
            print("########### Using human segmentor: SAM3...")
            self.sam = load_sam3(device, **kwargs)
            self.sam_func = run_sam3
        else:
            raise NotImplementedError
    
    def run_sam(self, img, boxes, **kwargs):
        return self.sam_func(self.sam, img, boxes)
        

def load_sam2(device, path):
    checkpoint = f"{path}/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

    import sys
    sys.path.append(path)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=device))
    predictor.model.eval()

    return predictor


def load_sam3(device, path):
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    
    model = build_sam3_image_model()
    predictor = Sam3Processor(model)
    return predictor


def run_sam2(sam_predictor, img, boxes):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sam_predictor.set_image(img)
        all_masks, all_scores = [], []
        for i in range(boxes.shape[0]):
            # First prediction: bbox only
            masks, scores, logits = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes[[i]],
                multimask_output=True,
            )
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]

            mask_1 = masks[0]
            score_1 = scores[0]
            all_masks.append(mask_1)
            all_scores.append(score_1)

            # cv2.imwrite(os.path.join(save_dir, f"{os.path.basename(image_path)[:-4]}_mask_{i}.jpg"), (mask_1 * 255).astype(np.uint8))
        all_masks = np.stack(all_masks)
        all_scores = np.stack(all_scores)

    return all_masks, all_scores


def run_sam3(sam_predictor, img, boxes):
    # switch bgr to rgb 
    img = img[:, :, ::-1].copy()
    img = Image.fromarray(img.astype('uint8'), 'RGB')
    
    if boxes is None or len(boxes) == 0:
        return np.empty((0, img.height, img.width), dtype=np.float32), np.empty((0,), dtype=np.float32)

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        inference_state = sam_predictor.set_image(img)
        # Prompt the model with text (since set_box_prompt is not available in some versions)
        output = sam_predictor.set_text_prompt(state=inference_state, prompt="person")
    
    # Get the detections from SAM3
    det_masks, det_boxes, det_scores = output["masks"], output["boxes"], output["scores"]
    det_masks = det_masks.float().squeeze(1).cpu().numpy()
    det_boxes = det_boxes.cpu().numpy()
    det_scores = det_scores.float().cpu().numpy()
    
    # Match input boxes to SAM3 detections using IoU to ensure 1-to-1 count
    matched_masks = []
    matched_scores = []
    
    h, w = img.height, img.width
    
    for box in boxes:
        best_iou = 0
        best_idx = -1
        
        for j, dbox in enumerate(det_boxes):
            # Calculate IoU
            ix1 = max(box[0], dbox[0])
            iy1 = max(box[1], dbox[1])
            ix2 = min(box[2], dbox[2])
            iy2 = min(box[3], dbox[3])
            
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            
            area1 = (box[2] - box[0]) * (box[3] - box[1])
            area2 = (dbox[2] - dbox[0]) * (dbox[3] - dbox[1])
            union = area1 + area2 - inter
            
            iou = inter / union if union > 0 else 0
            if iou > best_iou:
                best_iou = iou
                best_idx = j
                
        if best_idx != -1 and best_iou > 0.3:
            matched_masks.append(det_masks[best_idx])
            matched_scores.append(det_scores[best_idx])
        else:
            # Fallback: empty mask if no match
            matched_masks.append(np.zeros((h, w), dtype=np.float32))
            matched_scores.append(0.0)
            
    return np.stack(matched_masks), np.array(matched_scores)