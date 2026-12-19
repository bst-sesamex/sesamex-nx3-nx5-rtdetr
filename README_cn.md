[English](./README.md) | 简体中文

# RT-DETR

适用平台为 **NX-3000-D008-M** 和 **NX-5000-D016-M**。

官方原版 RT-DETR（`rtdetr_r18vd`，输入 640x640）目标检测部署示例。模型由 BSTNNX 8.3.1 为这两个平台编译。本仓库提供编译后的模型包、Python 与 C++ 示例、转换配置和测试报告。

## 概述

- **任务**：目标检测（COCO 80 类，端到端无需 NMS）
- **论文**：https://arxiv.org/abs/2304.08069
- **上游实现**：[lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)（Apache-2.0）
- **工具链**：BSTNNX 8.3.1 (`8.3.1-de1720ad`)
- **板端运行时**：libbsnnrt 0.13.0

训练代码不包含在本仓库中。

### 部署说明

- **NPU + CPU 动静分离架构**：
  - **NPU 侧（`rtdetr_r18vd` 模型包）**：执行 **PResNet-18vd Backbone + Pure-4D HybridEncoder（AIFI + CCFF）**；输入 `640x640` BGR 平面 uint8（硬件完成 BGR->RGB 及 `1/256` 缩放，首层卷积已折入 `256/255` 等价权重），输出三尺度特征图 `p3 [1,256,80,80]`、`p4 [1,256,40,40]`、`p5 [1,256,20,20]`。
  - **CPU 侧（`conversion/assets/rtdetr_r18vd/rtdetr_r18vd_decoder.onnx`）**：执行 3 层 Deformable Decoder（含 `TopK` 与 `GridSample`），输出 `pred_logits [1,300,80]` 与 `pred_boxes [1,300,4]`（无需 NMS）。
- **纯 4D 图改写**：将 AIFI 的 3D/5D Self-Attention 与 LayerNorm 等价改写为纯 4D NCHW（LayerNorm 采用 `[1, 20, 20, 256]` 排布满足 NPU 空间上限），改写误差 `max_abs_diff = 2.86e-6`。

### 上游预训练权重下载

- 官方权重（`rtdetr_r18vd_dec3_6x_coco_from_paddle.pth`）：https://github.com/lyuwenyu/storage/releases/download/v0.1/rtdetr_r18vd_dec3_6x_coco_from_paddle.pth （已导出纯 4D ONNX 随附于 `conversion/assets/rtdetr_r18vd/`）

## 支持的模型

| 模型 | 任务 | 输入 | 段数 | NX-3000-D008-M (FPS) | NX-5000-D016-M (FPS) |
|-|-|-|-:|-:|-:|
| `rtdetr_r18vd` | 目标检测 | 1x3x640x640 | 1 (NPU Encoder) | [54.17](benchmarks/a1000/rtdetr_r18vd-a1000/detect.md) | [83.97](benchmarks/c1200/rtdetr_r18vd-c1200/detect.md) |

仅统计 NPU 骨干网络和编码器，不含图像缩放或 CPU 解码。每个模型包使用随机输入，batch 为 1。首次预热后，在板端用单调时钟仅测量 `bsnn_run` 和 `bsnn_wait`，不计输入复制、显式内存同步及 CPU 前后处理。每轮执行 N 次并计算平均时延，取 3 轮平均时延的中位数。折算 FPS 为 1000 除以时延（毫秒）。单包速率采用工具未舍入的时延换算，分段合计采用报告中各段的毫秒值。稳定性测试独立计数。 [测试方法](./evaluator/README_cn.md)

## 模型包

| 平台 | 模型 | 包目录（按执行顺序） | 大小 | 编译配置 | 测试报告 |
|-|-|-|-:|-|-|
| NX-3000-D008-M | `rtdetr_r18vd` | `rtdetr_r18vd-a1000` | 15.7 MiB | [1](conversion/configs/a1000/rtdetr_r18vd-a1000/detect.yaml) | [1](benchmarks/a1000/rtdetr_r18vd-a1000/detect.md) |
| NX-5000-D016-M | `rtdetr_r18vd` | `rtdetr_r18vd-c1200` | 15.7 MiB | [1](conversion/configs/c1200/rtdetr_r18vd-c1200/detect.yaml) | [1](benchmarks/c1200/rtdetr_r18vd-c1200/detect.md) |

执行 `sh tools/verify.sh --chip <芯片> rtdetr_r18vd` 按 `manifest.yaml` 校验每个文件的 SHA256。

## 目录结构

```text
.
├── README.md / README_cn.md
├── LICENSE                                # MIT 许可
├── manifest.yaml                          # 模型索引与逐文件 SHA256
├── model/<chip>/<package>/                # 编译后的模型包
├── conversion/                            # 导出脚本、纯 4D ONNX 与编译配置
├── benchmarks/<chip>/<package>/<task>.md  # 逐包测试报告
├── runtime/{common,cpp,python}/           # Python 与 C++ 示例、公共头文件
├── evaluator/                             # 性能与精度评测说明
├── test_data/                             # 示例输入图像
├── tools/                                 # zoo.py、校验 / 运行 / 测速脚本、bsnn_bench
```

## 快速开始

在板端仓库根目录执行。C++ 示例需要 CMake、C++17 编译器及 OpenCV、libbsnnrt、libbsrpc 开发文件。下例使用 NX-5000-D016-M，NX-3000-D008-M 上将 `--chip c1200` 换成 `--chip a1000`，将 `-C1200` 换成 `-A1000`。C++ 示例只运行骨干网络和编码器，打印 p3、p4、p5 的输出信息。Python 示例需安装 ONNX Runtime 并保留 `conversion/assets/rtdetr_r18vd/rtdetr_r18vd_decoder.onnx` 才会执行 CPU 解码，否则跳过解码。完整检测的可视化结果保存到 `runtime/python/pybsnn_result.jpg`。

```bash
python3 tools/zoo.py list
sh tools/verify.sh --chip c1200 rtdetr_r18vd
sh tools/benchmark.sh rtdetr_r18vd --chip c1200
(cd runtime/python && python3 pybsnn_demo.py)
sh tools/build.sh
(cd runtime/cpp && bash run_demo.sh -C1200)
```
