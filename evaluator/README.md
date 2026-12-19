English | [简体中文](./README_cn.md)

# RT-DETR Evaluation

## 1. Prerequisites
- Conversion & simulation: `bsnn_tools:8.3.1` (NX-3000-D008-M & NX-5000-D016-M); Board runtime: `libbsnnrt 0.13.0` + `PyBSNN 0.2.0+0.13.0`.

## 2. Dataset
- First 200 images of COCO `val2017` (strictly disjoint from the 100-image `train2017` calibration set), resized to `640x640` RGB.

## 3. Usage
- Run NPU encoder (`p3/p4/p5`) followed by `rtdetr_r18vd_decoder.onnx` and evaluate `box mAP50-95` with `pycocotools`.

## 4. NPU inference benchmark

2026-12-18 · libbsnnrt 0.13.0 · firmware master-v8.0.0 · automatic engine selection.

| Board | System | Kernel | bstnpu driver |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds.

An independent two-call probe sets N to 50 below 15 ms, 20 from 15 to under 80 ms, 8 from 80 to under 300 ms, or 3 at 300 ms and above. Single-package rates use unrounded latency. Split estimates add the reported millisecond values. A separate stability test runs for at least five seconds and counts calls by completion status. Numbered links lead to the reports. Timing does not verify accuracy.

| Model | Packages | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `rtdetr_r18vd` | 1 | 18.460 / 54.17 ([1](../benchmarks/a1000/rtdetr_r18vd-a1000/detect.md)) | 11.909 / 83.97 ([1](../benchmarks/c1200/rtdetr_r18vd-c1200/detect.md)) |

### Reproduce on the board

Install g++ with C++17 support and the libbsnnrt and libbsrpc development files on the board. Start Bash at the repository root and select the target platform.

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip "$CHIP"
```

## 5. Quantization simulation accuracy (COCO `val2017` first 200 images)

| Platform / Variant | `box mAP50-95` | `box mAP50` | Delta vs Float (mAP50-95) |
| --- | ---: | ---: | ---: |
| Float baseline (Pure-4D Encoder + Decoder) | `0.4875` | `0.6434` | — |
| **NX-3000-D008-M (`rtdetr_r18vd-a1000`, `quant_model.onnx`)** | **`0.4689`** | `0.6208` | **`-1.86` pp** (Pass `< 4` pp) |
| **NX-5000-D016-M (`rtdetr_r18vd-c1200`, `quant_model.onnx`)** | **`0.4768`** | `0.6364` | **`-1.07` pp** (Pass `< 4` pp) |

- **BSTNNX 301 Quantization Cosine/PSNR**:
  - NX-3000-D008-M: `p3 cos=0.8536 (41.05 dB)`, `p4 cos=0.8256 (40.31 dB)`, `p5 cos=0.8694 (35.07 dB)`
  - NX-5000-D016-M: `p3 cos=0.8540 (41.07 dB)`, `p4 cos=0.8274 (40.38 dB)`, `p5 cos=0.8708 (35.13 dB)`

## 6. Performance Notes
Only the NPU backbone and encoder are timed. Resizing and CPU decoding are excluded.

## 7. Accuracy Notes
- Pure-4D AIFI rewrite matches PyTorch within `2.86e-6`; `256/255` fold matches within `4.29e-6`; compiled with `accuracy_level: 2` and `int16` priority.

## 8. Verification Summary
- The C++ sample checks backbone and encoder feature outputs only. Python runs the CPU decoder when both ONNX Runtime and the decoder file are available. On COCO-200, the mAP50-95 differences (quantized minus float) were −1.86 percentage points on NX-3000-D008-M and −1.07 on NX-5000-D016-M.
