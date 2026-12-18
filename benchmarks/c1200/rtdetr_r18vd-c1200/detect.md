# RT-DETR · `rtdetr_r18vd-c1200`

Object detection · NX-5 (C1200) · BSTNNX `8.3.1-de1720ad` · model `rtdetr_r18vd`

## Test environment

| Item | Value |
|---|---|
| Board | Aura · NX-5 (C1200) |
| System | BST OS `V2.1.1_20261210-224245_391612`, kernel `6.1.64-rt17` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.2.3`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **11.909 ms** (rounds: 11.909, 11.915, 11.905 ms, 50 inferences per round) |
| Equivalent rate | **83.97 FPS** |
| Probe latency | 11.986 ms |
| NPU memory | 65.1 MiB (weights 15.6 MiB, internal 46.2 MiB, I/O 3.3 MiB) |
| Stability | 412 inferences in 5.01 s, 0 failures |
| Model UID | `0x65b7b9ec` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors (`p3`, `p4`, `p5`) | | | |

## Package

Directory `model/c1200/rtdetr_r18vd-c1200/`, compiled from [`conversion/configs/c1200/rtdetr_r18vd-c1200/detect.yaml`](../../../conversion/configs/c1200/rtdetr_r18vd-c1200/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `rtdetr_r18vd.ModelGraph.bin` | 688 | `c648bbd2334235fd48ee2d58ca2ae1c486abc8c07249d3732ecdc415800af742` |
| `rtdetr_r18vd.ModelGraph.bin.txt` | 12,083 | `915fe525ee6168965e9ebd169a98c380caffd254796b282f664ed8836d9f0668` |
| `rtdetr_r18vd.meta` | 2,664 | `7dd209bcd4337c0f62d49684db91ec77c1f8ba0e11fe72ba4854b897f01e8d69` |
| `rtdetr_r18vd.sdag.bin` | 66,048 | `d51296710c5031135ae3712da4bede944e0b88ee2b7db3547945360957406260` |
| `weights.bin` | 16,344,576 | `bb4d9b0fc527e7a165f9da5a93acd84065c4945123d6f85748bc9729fa2fd105` |

## Reproduce

```bash
sh tools/verify.sh --chip c1200 rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip c1200
```
