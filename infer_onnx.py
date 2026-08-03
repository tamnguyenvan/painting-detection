#!/usr/bin/env python3
"""Run ONNX segmentation inference on images and save overlayed results.

Usage::
    python infer_onnx.py
    python infer_onnx.py --model ./rfdetr-seg-nano.onnx --images ./rfdetr_dataset/valid/images
    python infer_onnx.py --conf 0.3 --output ./results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_MODEL = Path("rfdetr-seg-nano.onnx")
DEFAULT_IMAGES = Path("rfdetr_dataset/valid/images")
DEFAULT_OUTPUT = Path("inference_results")
DEFAULT_CONF = 0.5

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def preprocess(image_path: Path, target_size: tuple[int, int]):
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    orig = img.size
    img = img.resize(target_size, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, 0), orig


def draw_overlay(image_path, boxes, scores, masks_logits, orig_size, alpha=0.45):
    from PIL import Image
    ow, oh = orig_size
    img = Image.open(image_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))

    for box, score, ml in zip(boxes, scores, masks_logits):
        x1, y1, x2, y2 = box
        x1, y1 = int(x1 * ow), int(y1 * oh)
        x2, y2 = int(x2 * ow), int(y2 * oh)

        mp = sigmoid(ml)
        mi = Image.fromarray((mp * 255).astype(np.uint8))
        mi = mi.resize((ow, oh), Image.BILINEAR)
        ma = (np.array(mi) > 127).astype(np.uint8) * 255

        fill = Image.new("RGBA", img.size, (255, 0, 0, 0))
        fill.putalpha(Image.fromarray((ma * alpha).astype(np.uint8), ))
        overlay = Image.alpha_composite(overlay, fill)

    return Image.alpha_composite(img, overlay).convert("RGB")


def main():
    import onnxruntime as ort

    p = argparse.ArgumentParser(description="ONNX seg inference")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--conf", type=float, default=DEFAULT_CONF)
    args = p.parse_args()

    assert args.model.exists(), f"Model not found: {args.model}"
    assert args.images.is_dir(), f"Image dir not found: {args.images}"
    args.output.mkdir(parents=True, exist_ok=True)

    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    _, _, ih, iw = sess.get_inputs()[0].shape
    print(f"Model: {args.model}  |  Input: {iw}x{ih}  |  Conf: {args.conf}")

    paths = sorted(p for p in args.images.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"})
    total = 0
    for i, ip in enumerate(paths, 1):
        try:
            t, osize = preprocess(ip, (iw, ih))
            dets_r, labels_r, masks_r = sess.run(None, {"input": t.astype(np.float32)})
            scores = sigmoid(labels_r[0, :, 0])
            keep = scores >= args.conf
            if not keep.any():
                continue
            dets, sc, ml = dets_r[0][keep], scores[keep], masks_r[0][keep]
            out = draw_overlay(ip, dets, sc, ml, osize)
            out.save(args.output / f"{ip.stem}_overlay.png", format="PNG")
            total += len(dets)
            print(f"  [{i:3d}/{len(paths)}] {ip.name}  →  {len(dets)} detections")
        except Exception as e:
            print(f"  [{i:3d}/{len(paths)}] {ip.name}  —  ERROR: {e}")

    print(f"\nDone — {total} detections across {len(paths)} images → {args.output.resolve()}")


if __name__ == "__main__":
    main()
