English | [简体中文](./README_cn.md)

# RT-DETR Conversion Notes

1. **Export Pure-4D ONNX**:
   - Use `assets/rtdetr_r18vd/export_rtdetr_r18vd.py` on official `rtdetr_r18vd_dec3_6x_coco_from_paddle.pth` to export `rtdetr_r18vd_encoder_4d_s256.onnx` (`max_abs_diff = 2.86e-6`) and `rtdetr_r18vd_decoder.onnx`.
2. **Compile with BSTNNX 8.3.1**:
   - Place 100 COCO 640x640 BGR PNG calibration images under `calibration_images/rtdetr_r18vd/`.
   - Run `bstnnx_run --config configs/<chip>/rtdetr_r18vd-<chip>/detect.yaml` inside `bsnn_tools:8.3.1`.
