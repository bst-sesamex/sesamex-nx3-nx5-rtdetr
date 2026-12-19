[English](./README.md) | 简体中文

# RT-DETR 评测说明

## 1. 环境准备
- 转换与仿真：`bsnn_tools:8.3.1`（NX-3000-D008-M & NX-5000-D016-M）；板端运行：`libbsnnrt 0.13.0` + `PyBSNN 0.2.0+0.13.0`。

## 2. 数据集
- COCO `val2017` 前 200 张图像（与 100 张 `train2017` 校准集严格不重叠），输入直接双线性缩放至 `640x640` RGB。

## 3. 使用方法
- NPU Encoder 推理输出 `[p3, p4, p5]` 后接入 `rtdetr_r18vd_decoder.onnx` 解码 300 个预测框并按 `pycocotools` 计算 `box mAP50-95`。

## 4. NPU 推理基准

2026-12-18 · libbsnnrt 0.13.0 · 固件 master-v8.0.0 · 自动选核。

| 板卡 | 系统 | 内核 | bstnpu 驱动 |
|---|---|---|---|
| NX-3000-D008-M | 2.1.0_20261117-001338_371859 | 5.10.59+2.0.0-rt52 | 0.1.5 |
| NX-5000-D016-M | V2.1.1_20261210-224245_391612 | 6.1.64-rt17 | 0.2.3 |

每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。

先独立探测两次调用的平均时延。低于 15 ms、15 至不足 80 ms、80 至不足 300 ms、300 ms 及以上分别使用 50、20、8、3 次。单包折算速率由工具使用未舍入时延计算。多包使用各段报告中的毫秒值相加。稳定性测试另行连续运行至少 5 秒，按执行状态统计调用次数。数字链接指向逐包报告。本次测试不验证精度。

| 模型 | 包数 | NX-3000-D008-M (ms / FPS) | NX-5000-D016-M (ms / FPS) |
|---|---:|---:|---:|
| `rtdetr_r18vd` | 1 | 18.460 / 54.17 ([1](../benchmarks/a1000/rtdetr_r18vd-a1000/detect.md)) | 11.909 / 83.97 ([1](../benchmarks/c1200/rtdetr_r18vd-c1200/detect.md)) |

### 复测步骤

在目标板安装 g++（C++17）、libbsnnrt 和 libbsrpc 开发文件。从仓库根目录在 Bash 中执行，按板卡选择一个平台。

```bash
CHIP=c1200  # NX-5000-D016-M: c1200, NX-3000-D008-M: a1000
sh tools/bench/build.sh
sh tools/verify.sh --chip "$CHIP" rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip "$CHIP"
```

## 5. 量化仿真精度（COCO `val2017` 前 200 张）

| 平台 / 版本 | `box mAP50-95` | `box mAP50` | 相对浮点差值 (mAP50-95) |
| --- | ---: | ---: | ---: |
| 浮点基线（Pure-4D Encoder + Decoder） | `0.4875` | `0.6434` | — |
| **NX-3000-D008-M (`rtdetr_r18vd-a1000`, `quant_model.onnx`)** | **`0.4689`** | `0.6208` | **`-1.86`**（达标 `< 4` 点） |
| **NX-5000-D016-M (`rtdetr_r18vd-c1200`, `quant_model.onnx`)** | **`0.4768`** | `0.6364` | **`-1.07`**（达标 `< 4` 点） |

- **BSTNNX 301 量化输出相似度**：
  - NX-3000-D008-M：`p3 cosine=0.8536 (PSNR 41.05)`、`p4 cosine=0.8256 (PSNR 40.31)`、`p5 cosine=0.8694 (PSNR 35.07)`
  - NX-5000-D016-M：`p3 cosine=0.8540 (PSNR 41.07)`、`p4 cosine=0.8274 (PSNR 40.38)`、`p5 cosine=0.8708 (PSNR 35.13)`

## 6. 性能说明
此处仅测 NPU 骨干网络和编码器，不含图像缩放与 CPU 解码。

## 7. 精度说明
- 纯 4D AIFI 改写与原版 PyTorch 最大误差 `2.86e-6`；`256/255` 缩放折入首层卷积误差 `4.29e-6`；编译开启 `accuracy_level: 2` + `weight_perchannel` + `DSP/EDP/GEMM_int16_priority: true`。

## 8. 验证结论
- C++ 示例仅验证骨干网络和编码器的特征输出。Python 示例在解码器文件及 ONNX Runtime 均可用时执行 CPU 解码。COCO-200 的 mAP50-95 差值（量化值减去浮点值）为 NX-3000-D008-M −1.86 个百分点、NX-5000-D016-M −1.07 个百分点。
