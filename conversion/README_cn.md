[English](./README.md) | 简体中文

# RT-DETR 转换与编译说明

1. **导出纯 4D ONNX**：
   - 使用 `assets/rtdetr_r18vd/export_rtdetr_r18vd.py` 从官方权重 `rtdetr_r18vd_dec3_6x_coco_from_paddle.pth` 导出：
     - `rtdetr_r18vd_encoder_4d_s256.onnx`（Backbone + Pure-4D AIFI + CCFF，首层卷积折入 `256/255`，与原版 PyTorch 数值误差 `max_abs_diff = 2.86e-6`）
     - `rtdetr_r18vd_decoder.onnx`（3 层 Deformable Decoder，CPU/ORT 执行）
2. **BSTNNX 8.3.1 编译**：
   - 准备 100 张 COCO 640x640 BGR PNG 校准图置于 `calibration_images/rtdetr_r18vd/`；
   - 在 `bsnn_tools:8.3.1` 容器中执行：
     - NX-3000-D008-M：`bstnnx_run --config configs/a1000/rtdetr_r18vd-a1000/detect.yaml`
     - NX-5000-D016-M：`bstnnx_run --config configs/c1200/rtdetr_r18vd-c1200/detect.yaml`
