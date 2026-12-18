# RT-DETR · `rtdetr_r18vd-a1000`

Object detection · NX-3 (A1000) · BSTNNX `8.3.1-de1720ad` · model `rtdetr_r18vd`

## Test environment

| Item | Value |
|---|---|
| Board | Kalos · NX-3 (A1000) |
| System | BST OS `2.1.0_20261117-001338_371859`, kernel `5.10.59+2.0.0-rt52` |
| Runtime | libbsnnrt `0.13.0`, bstnpu `0.1.5`, firmware `master-v8.0.0`, auto engine |
| Tool | `tools/bench/bsnn_bench` (native C++17 build) |
| Method | Random input, batch 1. One untimed warm-up. Each of three rounds averages N synchronous `bsnn_run` + `bsnn_wait` calls. Report the median of the round means. Exclude input copies, explicit memory synchronization, CPU preprocessing and postprocessing. |
| Round length | A separate probe selects 50, 20, 8 or 3 calls per round at thresholds of 15, 80 and 300 ms. |
| Stability | Separate back-to-back run for at least 5 seconds after timing. |
| Date | 2026-12-18 |

## Results

| Item | Value |
|---|---|
| Timing status | Completed |
| Latency (median) | **18.460 ms** (rounds: 18.460, 18.460, 18.459 ms, 20 inferences per round) |
| Equivalent rate | **54.17 FPS** |
| Probe latency | 18.465 ms |
| NPU memory | 62.0 MiB (weights 15.6 MiB, internal 43.1 MiB, I/O 3.3 MiB) |
| Stability | 266 inferences in 5.01 s, 0 failures |
| Model UID | `0x343e45d7` |

Equivalent FPS uses the unrounded package latency. A split-model estimate sums the displayed per-package latencies once each, excluding inter-stage work and repeated calls. Stability counts use a separate wall-clock interval. This timing test does not validate output accuracy.

## Inputs and outputs

| Tensor | Shape | Type | Format | Layout |
|-|-|-|-|-|
| input `images` | 1x3x640x640 | UINT8 | RGB888P | WHD |
| outputs | 3 tensors (`p3`, `p4`, `p5`) | | | |

## Package

Directory `model/a1000/rtdetr_r18vd-a1000/`, compiled from [`conversion/configs/a1000/rtdetr_r18vd-a1000/detect.yaml`](../../../conversion/configs/a1000/rtdetr_r18vd-a1000/detect.yaml).

| File | Size (bytes) | SHA256 |
|-|-:|-|
| `rtdetr_r18vd.ModelGraph.bin` | 688 | `c648bbd2334235fd48ee2d58ca2ae1c486abc8c07249d3732ecdc415800af742` |
| `rtdetr_r18vd.ModelGraph.bin.txt` | 12,083 | `915fe525ee6168965e9ebd169a98c380caffd254796b282f664ed8836d9f0668` |
| `rtdetr_r18vd.meta` | 2,665 | `7a20057403c06697e79f810cb47456d366bbfa2ba6d7ac99300349ee96222a99` |
| `rtdetr_r18vd.sdag.bin` | 70,656 | `baf950009553e5feb6d3cfe67328c8efa2d259a5cc00422a723628fb45fd2e58` |
| `weights.bin` | 16,344,384 | `4b7a4e150db2a0d6bc3022fca91d2b2ec1df5fdbede89c0c6ebe7cee727477db` |

## Reproduce

```bash
sh tools/verify.sh --chip a1000 rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip a1000
```
