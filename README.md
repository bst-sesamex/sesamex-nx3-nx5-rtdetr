English | [简体中文](./README_cn.md)

# RT-DETR

Supported platforms: **NX-3000-D008-M** and **NX-5000-D016-M**.

Official RT-DETR (`rtdetr_r18vd`, 640x640 input) object detection deployment sample compiled with BSTNNX 8.3.1 for SesameX NX-3000-D008-M and NX-5000-D016-M.

## Overview

- **Task**: Object Detection (COCO 80 classes, NMS-free end-to-end)
- **Paper**: https://arxiv.org/abs/2304.08069
- **Upstream**: [lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR) (Apache-2.0)
- **Toolchain**: BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **Board Runtime**: libbsnnrt 0.13.0

Training code is not included in this repository.

### Deployment Notes

- **Hybrid NPU + CPU Split**:
  - **NPU (`rtdetr_r18vd` package)**: runs **PResNet-18vd Backbone + Pure-4D HybridEncoder (AIFI + CCFF)**; takes 640x640 BGR planar uint8 (hardware BGR->RGB and `1/256` scale with `256/255` folded into `conv1_1`), outputs `p3 [1,256,80,80]`, `p4 [1,256,40,40]`, `p5 [1,256,20,20]`.
  - **CPU (`conversion/assets/rtdetr_r18vd/rtdetr_r18vd_decoder.onnx`)**: runs the 3-layer Deformable Decoder (`TopK` + `GridSample`), outputting `pred_logits [1,300,80]` and `pred_boxes [1,300,4]`.
- **Pure-4D Rewrite**: AIFI attention and LayerNorm rewritten to pure 4D NCHW (`max_abs_diff = 2.86e-6` vs original PyTorch).

## Supported Models

| Model | Task | Input | Stages | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `rtdetr_r18vd` | Object Detection | 1x3x640x640 | 1 (NPU Encoder) | [54.17](benchmarks/a1000/rtdetr_r18vd-a1000/detect.md) | [83.97](benchmarks/c1200/rtdetr_r18vd-c1200/detect.md) |

Timing covers the NPU backbone and encoder only. Image resizing and CPU decoding are excluded. Each package runs with random inputs and batch size 1. After one warm-up, a monotonic clock on the board measures only `bsnn_run` and `bsnn_wait`. Input copies, explicit memory synchronization and CPU pre- and post-processing are excluded. Each of three rounds averages N calls. The reported latency is the median of the three round means. Equivalent FPS is 1000 divided by latency in milliseconds. Single-package rates use the unrounded latency. Split-model sums use the displayed millisecond values. Stability is measured separately. [Method](./evaluator/README.md)

## Model Packages

| Platform | Model | Package Directory | Size | Config | Benchmark |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `rtdetr_r18vd` | `rtdetr_r18vd-a1000` | 15.7 MiB | [1](conversion/configs/a1000/rtdetr_r18vd-a1000/detect.yaml) | [1](benchmarks/a1000/rtdetr_r18vd-a1000/detect.md) |
| NX-5000-D016-M | `rtdetr_r18vd` | `rtdetr_r18vd-c1200` | 15.7 MiB | [1](conversion/configs/c1200/rtdetr_r18vd-c1200/detect.yaml) | [1](benchmarks/c1200/rtdetr_r18vd-c1200/detect.md) |

Run `sh tools/verify.sh --chip <chip> rtdetr_r18vd` to verify per-file SHA256 checksums against `manifest.yaml`.

## Quick Start

Run from the repository root on NX-5000-D016-M. Building the C++ sample requires CMake, a C++17 compiler and development files for OpenCV, libbsnnrt and libbsrpc. On NX-3000-D008-M replace `--chip c1200` with `--chip a1000` and `-C1200` with `-A1000`. The C++ sample runs the backbone and encoder and reports p3, p4 and p5. The Python sample skips CPU decoding unless ONNX Runtime and `conversion/assets/rtdetr_r18vd/rtdetr_r18vd_decoder.onnx` are available.

The complete Python detection example saves `runtime/python/pybsnn_result.jpg`.

```bash
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip c1200
(cd runtime/python && python3 pybsnn_demo.py)
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh -C1200)
```
