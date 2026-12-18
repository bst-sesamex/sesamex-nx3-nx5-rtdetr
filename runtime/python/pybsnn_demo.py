#!/usr/bin/env python3
"""PyBSNN demo for official RT-DETR-R18 (NPU Backbone+HybridEncoder + CPU ORT Decoder)."""
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pybsnn import BSNNLite

BASE_DIR = Path(__file__).resolve().parent
_cands = [BASE_DIR.parent / "common"]
if len(BASE_DIR.parents) > 4:
    _cands.append(BASE_DIR.parents[4] / "utils/py_utils/deploy")
for cand in _cands:
    if cand.is_dir():
        sys.path.insert(0, str(cand))
from pybsnn_paths import as_chw_uint8, resolve_model_dir, resolve_prebuild_asset


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--decoder", default=str(BASE_DIR.parents[1] / "conversion/assets/rtdetr_r18vd/rtdetr_r18vd_decoder.onnx"))
    ap.add_argument("--image", default=None)
    ap.add_argument("--conf", type=float, default=0.45)
    args = ap.parse_args()

    model_dir = args.model or resolve_model_dir(str(BASE_DIR), "rtdetr_r18vd")
    image_path = args.image or resolve_prebuild_asset(str(BASE_DIR), "000000000139.jpg")
    bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if bgr is None:
        print(f"Error: cannot read image {image_path}")
        return 1
    h0, w0 = bgr.shape[:2]
    resized = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
    chw = as_chw_uint8(resized)

    net = BSNNLite(model_dir)
    _ = net.inference([chw])
    t0 = time.perf_counter()
    outs = net.inference([chw])
    infer_ms = (time.perf_counter() - t0) * 1000.0
    print(f"-> bsnn model inference time : {infer_ms:.3f} ms")
    print(f"-> NPU encoder outputs: {[np.asarray(o).shape for o in outs]}")

    if os.path.isfile(args.decoder):
        try:
            import onnxruntime as ort
            sess_d = ort.InferenceSession(args.decoder, providers=["CPUExecutionProvider"])
            p3, p4, p5 = [np.asarray(o, dtype=np.float32).reshape(1, 256, s, s) for o, s in zip(outs, (80, 40, 20))]
            logits, boxes = sess_d.run(None, {"p3": p3, "p4": p4, "p5": p5})
            probs = sigmoid(logits[0])
            scores = probs.max(axis=-1)
            labels = probs.argmax(axis=-1)
            keep = scores >= args.conf
            print(f"-> Detected {int(keep.sum())} objects (conf>={args.conf})")
            vis = bgr.copy()
            for sc, lb, b in zip(scores[keep], labels[keep], boxes[0][keep]):
                cx, cy, bw, bh = b[0] * w0, b[1] * h0, b[2] * w0, b[3] * h0
                x1, y1, x2, y2 = int(cx - bw / 2), int(cy - bh / 2), int(cx + bw / 2), int(cy + bh / 2)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"c{int(lb)}:{sc:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imwrite(str(BASE_DIR / "pybsnn_result.jpg"), vis)
            print("Saved result to pybsnn_result.jpg")
        except ImportError:
            print("Note: onnxruntime not installed; skipping CPU decoder stage.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
