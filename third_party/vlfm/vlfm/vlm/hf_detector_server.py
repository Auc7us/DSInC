"""Drop-in replacement for the GroundingDINO server (same /gdino endpoint and payload) backed by
a Hugging Face zero-shot detector (MM-Grounding-DINO, LLMDet, OWLv2, ...).

Request: {"image": <jpeg b64>, "caption": "cls a . cls b ."}  ->  {"boxes": normalized xyxy,
"logits": scores, "phrases": class names (exactly as in the caption)}, like GroundingDINO.
Point the policy at it with GROUNDING_DINO_PORT=<port>.

usage (vlfm_up env, from third_party/vlfm):
  python -m vlfm.vlm.hf_detector_server --model <hf id> --port 12183 [--box_threshold 0.25]
"""
import argparse
from typing import List

import numpy as np
import torch
from PIL import Image

from .server_wrapper import host_model, str_to_image


def caption_to_classes(caption: str) -> List[str]:
    return [c.strip() for c in caption.split(" . ") if c.strip(" .")] if caption else []


class HFDetector:
    def __init__(self, model_id: str, box_threshold: float, text_threshold: float, device: str = "cuda",
                 shortest_edge: int = 0, longest_edge: int = 0):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        self.device = device
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.is_owl = "owl" in self.model.config.model_type
        # Input resize (0 = processor default, 800/1333 for Grounding-DINO-style models). Native
        # 480x640 frames upscaled to 800 cost ~2.8x the encoder memory.
        self.size_kwargs = ({"size": {"shortest_edge": int(shortest_edge), "longest_edge": int(longest_edge or 1333)}}
                            if shortest_edge else {})

    @torch.inference_mode()
    def predict(self, image: np.ndarray, caption: str) -> dict:
        classes = [c.rstrip(" .") for c in caption_to_classes(caption)]
        empty = {"boxes": [], "logits": [], "phrases": []}
        if not classes:
            return empty
        h, w = image.shape[:2]
        pil = Image.fromarray(image[..., :3])
        inputs = self.processor(images=pil, text=[classes], return_tensors="pt", **self.size_kwargs).to(self.device)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        outputs = self.model(**inputs)
        sizes = torch.tensor([[h, w]], device=self.device)
        if self.is_owl:
            res = self.processor.post_process_grounded_object_detection(
                outputs, threshold=self.box_threshold, target_sizes=sizes, text_labels=[classes])[0]
        else:
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold,
                text_threshold=self.text_threshold, target_sizes=sizes, text_labels=[classes])[0]
        labels = res.get("text_labels", res.get("labels"))
        boxes, logits, phrases = [], [], []
        for box, score, lab in zip(res["boxes"].float().cpu().numpy(), res["scores"].float().cpu().numpy(), labels):
            lab = classes[int(lab)] if not isinstance(lab, str) else lab.strip()
            if lab not in classes:   # GroundingDINO-style partial phrases: keep exact class names only
                continue
            x0, y0, x1, y1 = [float(v) for v in box]
            boxes.append([(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h])
            logits.append(float(score))
            phrases.append(lab)
        return {"boxes": boxes, "logits": logits, "phrases": phrases}

    def process_payload(self, payload: dict) -> dict:
        image, caption = str_to_image(payload["image"]), payload.get("caption", "")
        try:
            out = self.predict(image, caption)
        except torch.OutOfMemoryError:     # shared GPU: free cached blocks and retry once
            torch.cuda.empty_cache()
            out = self.predict(image, caption)
        # Wire format = GroundingDINO server's ObjectDetections.to_json(): normalized xyxy
        # (GroundingDINOClient reads it with from_json(fmt="xyxy")). predict() stays cxcywh.
        out["boxes"] = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in out["boxes"]]
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--port", type=int, default=12183)
    p.add_argument("--box_threshold", type=float, default=0.25)
    p.add_argument("--text_threshold", type=float, default=0.25)
    p.add_argument("--shortest_edge", type=int, default=0)
    p.add_argument("--longest_edge", type=int, default=0)
    a = p.parse_args()
    det = HFDetector(a.model, a.box_threshold, a.text_threshold,
                     shortest_edge=a.shortest_edge, longest_edge=a.longest_edge)
    print(f"Model loaded! Hosting {a.model} on port {a.port}...")
    host_model(det, name="gdino", port=a.port)
