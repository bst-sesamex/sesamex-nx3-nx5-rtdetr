import os
import sys
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort

WORKDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(WORKDIR, "rtdetr_pytorch"))

import types; sys.modules["src.data"] = types.ModuleType("src.data"); sys.modules["src.nn.backbone.regnet"] = types.ModuleType("src.nn.backbone.regnet")
from src.core import YAMLConfig


class Pure4DAIFI(nn.Module):
    """Mathematically equivalent Pure-4D NCHW replacement for RT-DETR AIFI (1-layer TransformerEncoder)."""
    def __init__(self, orig_layer: nn.Module, pos_embed_2d: torch.Tensor):
        super().__init__()
        attn = orig_layer.self_attn
        d_model = attn.embed_dim
        nhead = attn.num_heads
        head_dim = d_model // nhead
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

        # Register constant 4D pos_embed [1, d_model, 1, L]
        pe = pos_embed_2d.detach().clone().permute(0, 2, 1).unsqueeze(2).contiguous()
        self.register_buffer("pos_embed_4d", pe)

        w_q, w_k, w_v = attn.in_proj_weight.detach().chunk(3, dim=0)
        b_q, b_k, b_v = attn.in_proj_bias.detach().chunk(3, dim=0)

        self.q_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
        self.k_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
        self.v_proj = nn.Conv2d(d_model, d_model, 1, bias=True)
        self.out_proj = nn.Conv2d(d_model, d_model, 1, bias=True)

        # Fold attention scale 1/sqrt(head_dim) into q_proj
        self.q_proj.weight.data.copy_((w_q * self.scale).view(d_model, d_model, 1, 1))
        self.q_proj.bias.data.copy_(b_q * self.scale)
        self.k_proj.weight.data.copy_(w_k.view(d_model, d_model, 1, 1))
        self.k_proj.bias.data.copy_(b_k)
        self.v_proj.weight.data.copy_(w_v.view(d_model, d_model, 1, 1))
        self.v_proj.bias.data.copy_(b_v)
        self.out_proj.weight.data.copy_(attn.out_proj.weight.detach().view(d_model, d_model, 1, 1))
        self.out_proj.bias.data.copy_(attn.out_proj.bias.detach())

        self.norm1 = copy.deepcopy(orig_layer.norm1)
        self.norm2 = copy.deepcopy(orig_layer.norm2)

        ffn_dim = orig_layer.linear1.out_features
        self.ffn1 = nn.Conv2d(d_model, ffn_dim, 1, bias=True)
        self.ffn2 = nn.Conv2d(ffn_dim, d_model, 1, bias=True)
        self.ffn1.weight.data.copy_(orig_layer.linear1.weight.detach().view(ffn_dim, d_model, 1, 1))
        self.ffn1.bias.data.copy_(orig_layer.linear1.bias.detach())
        self.ffn2.weight.data.copy_(orig_layer.linear2.weight.detach().view(d_model, ffn_dim, 1, 1))
        self.ffn2.bias.data.copy_(orig_layer.linear2.bias.detach())
        self.act = copy.deepcopy(orig_layer.activation)

    def _ln_4d(self, x: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
        # x: [1, C, 1, 400] -> [1, 20, 20, C] so H*W=20*256=5120 < 63K NPU limit!
        b, c, _, l = x.shape
        y = x.reshape(b, c, 20, 20).permute(0, 2, 3, 1).contiguous()
        y = ln(y)
        return y.permute(0, 3, 1, 2).contiguous().reshape(b, c, 1, l)

    def forward(self, feat_2d: torch.Tensor) -> torch.Tensor:
        # feat_2d: [1, C, H, W] -> [1, C, 1, L]
        b, c, h, w = feat_2d.shape
        L = h * w
        x = feat_2d.reshape(b, c, 1, L)
        xk = x + self.pos_embed_4d

        q = self.q_proj(xk).reshape(b, self.nhead, self.head_dim, L).permute(0, 1, 3, 2)  # [1, nh, L, hd]
        k = self.k_proj(xk).reshape(b, self.nhead, self.head_dim, L)                       # [1, nh, hd, L]
        v = self.v_proj(x).reshape(b, self.nhead, self.head_dim, L).permute(0, 1, 3, 2)   # [1, nh, L, hd]

        attn = torch.matmul(q, k)                  # [1, nh, L, L]
        attn = torch.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)                # [1, nh, L, hd]
        out = out.permute(0, 1, 3, 2).contiguous().reshape(b, c, 1, L)
        out = self.out_proj(out)

        x = self._ln_4d(x + out, self.norm1)
        ffn = self.ffn2(self.act(self.ffn1(x)))
        x = self._ln_4d(x + ffn, self.norm2)
        return x.reshape(b, c, h, w)


class Pure4DEncoderWrapper(nn.Module):
    def __init__(self, rtdetr_model: nn.Module):
        super().__init__()
        self.backbone = rtdetr_model.backbone
        self.enc = rtdetr_model.encoder
        # Build 4D AIFI for use_encoder_idx=[2] (20x20)
        pe = self.enc.build_2d_sincos_position_embedding(20, 20, self.enc.hidden_dim, self.enc.pe_temperature)
        self.aifi_4d = Pure4DAIFI(self.enc.encoder[0].layers[0], pe)

    def forward(self, x: torch.Tensor):
        feats = self.backbone(x)
        proj_feats = [self.enc.input_proj[i](feat) for i, feat in enumerate(feats)]
        proj_feats[2] = self.aifi_4d(proj_feats[2])

        # FPN top-down
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.enc.in_channels) - 1, 0, -1):
            feat_high = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_high = self.enc.lateral_convs[len(self.enc.in_channels) - 1 - idx](feat_high)
            inner_outs[0] = feat_high
            upsample_feat = nn.functional.interpolate(feat_high, scale_factor=2.0, mode="nearest")
            inner_out = self.enc.fpn_blocks[len(self.enc.in_channels) - 1 - idx](torch.cat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        # PAN bottom-up
        outs = [inner_outs[0]]
        for idx in range(len(self.enc.in_channels) - 1):
            feat_low = outs[-1]
            feat_high = inner_outs[idx + 1]
            downsample_feat = self.enc.downsample_convs[idx](feat_low)
            out = self.enc.pan_blocks[idx](torch.cat([downsample_feat, feat_high], dim=1))
            outs.append(out)
        return outs[0], outs[1], outs[2]


class DecoderWrapper(nn.Module):
    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor):
        out = self.decoder([p3, p4, p5])
        return out["pred_logits"], out["pred_boxes"]


def main():
    cfg_path = os.path.join(WORKDIR, "rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_6x_coco.yml")
    ckpt_path = os.path.join(WORKDIR, "rtdetr_r18vd_dec3_6x_coco_from_paddle.pth")
    cfg = YAMLConfig(cfg_path, resume=ckpt_path)
    cfg.yaml_cfg["PResNet"]["pretrained"] = False
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.deploy().eval()

    # 1. Verify Pure4DEncoderWrapper == original backbone+encoder
    enc_4d = Pure4DEncoderWrapper(copy.deepcopy(model)).eval()
    dec_wrap = DecoderWrapper(copy.deepcopy(model.decoder)).eval()

    torch.manual_seed(42)
    x_f32 = torch.rand(1, 3, 640, 640, dtype=torch.float32)
    with torch.no_grad():
        ref_feats = model.encoder(model.backbone(x_f32))
        new_feats = enc_4d(x_f32)
        max_diffs = [float((a - b).abs().max()) for a, b in zip(ref_feats, new_feats)]
        print(f"[Verify Pure4D vs Orig] max_abs_diffs = {max_diffs}")
        assert max(max_diffs) < 1e-4, f"Mismatch too large: {max_diffs}"

    # 2. Export float32 Pure-4D encoder (for float baseline) + scale-folded encoder (for BSNN 1/256)
    enc_f32_path = os.path.join(WORKDIR, "rtdetr_r18vd_encoder_f32.onnx")
    dec_path = os.path.join(WORKDIR, "rtdetr_r18vd_decoder.onnx")
    torch.onnx.export(
        enc_4d, (x_f32,), enc_f32_path,
        input_names=["images"], output_names=["p3", "p4", "p5"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    torch.onnx.export(
        dec_wrap, new_feats, dec_path,
        input_names=["p3", "p4", "p5"], output_names=["pred_logits", "pred_boxes"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    # Fold 256/255 into first conv weight so BSNN input scale=1/256 (=16/4096) matches exact 1/255!
    enc_s256 = copy.deepcopy(enc_4d).eval()
    first_conv = enc_s256.backbone.conv1.conv1_1.conv
    first_conv.weight.data.mul_(256.0 / 255.0)
    with torch.no_grad():
        x_u8 = torch.randint(0, 256, (1, 3, 640, 640), dtype=torch.uint8)
        ref_u = enc_4d(x_u8.float() / 255.0)
        new_u = enc_s256(x_u8.float() / 256.0)
        fold_diffs = [float((a - b).abs().max()) for a, b in zip(ref_u, new_u)]
        print(f"[Verify 256/255 Fold] max_abs_diffs = {fold_diffs}")
        assert max(fold_diffs) < 1e-4

    enc_npu_path = os.path.join(WORKDIR, "rtdetr_r18vd_encoder_4d_s256.onnx")
    torch.onnx.export(
        enc_s256, (x_f32,), enc_npu_path,
        input_names=["images"], output_names=["p3", "p4", "p5"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )

    # Quick ORT sanity check on exported ONNX
    sess_e = ort.InferenceSession(enc_f32_path, providers=["CPUExecutionProvider"])
    sess_d = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])
    ep = sess_e.run(None, {"images": x_f32.numpy()})
    logits, boxes = sess_d.run(None, {"p3": ep[0], "p4": ep[1], "p5": ep[2]})
    print(f"[ORT OK] encoder_f32 -> {[a.shape for a in ep]}, decoder -> logits={logits.shape}, boxes={boxes.shape}")
    print(f"Exported:\n  {enc_npu_path}\n  {dec_path}")


if __name__ == "__main__":
    main()
