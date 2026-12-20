from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Resize

from .channel_attention import resnet18_pos_attention
from .position_transformer import VisionTransformer_POS
from .graph import SpatialTokenGraphLayer, deterministic_grid_pool2d


def clean_state(path):
    payload = torch.load(path, map_location="cpu")
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    return {
        key[len("module."):] if key.startswith("module.") else key: value
        for key, value in state.items()
    }


class MMNetFeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv_act = nn.Sequential(
            nn.Conv2d(3, 180, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(180), nn.ReLU(inplace=True),
        )
        self.vit_pos = VisionTransformer_POS(
            img_size=14, patch_size=1, embed_dim=512, depth=2, num_heads=4,
            mlp_ratio=4, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), drop_path_rate=0.0,
        )
        self.resize = Resize([14, 14])
        self.main_branch = resnet18_pos_attention(class_num=5)

    def _encode_map(self, onset, apex):
        batch = onset.size(0)
        position = self.vit_pos(self.resize(onset)).transpose(1, 2)
        position = position.reshape(batch, 512, 14, 14)
        activation = self.conv_act(apex - onset)
        branch = self.main_branch
        value = branch.conv1(activation)
        value = branch.bn1(value)
        value = branch.relu(value)
        value, attn1, _ = branch.layer1((value, None, True))
        attn1 = branch.maxpool(attn1)
        value, attn2, _ = branch.layer2((value, attn1, True))
        attn2 = branch.maxpool(attn2)
        value, attn3, _ = branch.layer3((value, attn2, True))
        attn3 = branch.maxpool(attn3)
        value, _, _ = branch.layer4((value, attn3, True))
        return value + position

    def forward_map_and_fc5(self, onset, apex):
        feature_map = self._encode_map(onset, apex)
        fc5 = self.main_branch.fc(torch.flatten(feature_map, 1))
        return feature_map, fc5


class AUTokenEncoder(nn.Module):

    def __init__(self, vocab_size, emb_dim=128, out_dim=256, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(max(int(vocab_size), 1), int(emb_dim))
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ids, mask):
        return self.proj(self.emb(ids)) * mask.unsqueeze(-1).to(self.emb.weight.dtype)


class AUVectorEncoder(nn.Module):

    def __init__(self, vocab_size, emb_dim=128, out_dim=256, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(max(int(vocab_size), 1), emb_dim)
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, ids, mask):
        value = self.emb(ids)
        valid = mask.unsqueeze(-1).to(value.dtype)
        valid_count = valid.sum(dim=1)
        pooled = (value * valid).sum(dim=1) / valid_count.clamp_min(1.0)
        return self.proj(pooled) * (valid_count > 0).to(value.dtype)


class SpatialTokenGraphFusionHead(nn.Module):
    def __init__(self, rgb_channels=512, event_channels=32, d_model=256,
                 vocab_size=15, au_emb_dim=128, grid_size=4,
                 graph_layers=2, dropout=0.1):
        super().__init__()
        self.grid_size = int(grid_size)
        self.num_visual_tokens = self.grid_size ** 2
        self.rgb_proj = nn.Sequential(
            nn.Linear(rgb_channels, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.event_proj = nn.Sequential(
            nn.Linear(event_channels, d_model), nn.LayerNorm(d_model), nn.GELU()
        )
        self.rgb_au_encoder = AUTokenEncoder(vocab_size, au_emb_dim, d_model, dropout)
        self.event_au_encoder = AUTokenEncoder(vocab_size, au_emb_dim, d_model, dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.node_type = nn.Parameter(torch.zeros(1, 5, d_model))
        self.rgb_position = nn.Parameter(torch.zeros(1, self.num_visual_tokens, d_model))
        self.event_position = nn.Parameter(torch.zeros(1, self.num_visual_tokens, d_model))
        self.layers = nn.ModuleList([
            SpatialTokenGraphLayer(d_model, dropout)
            for _ in range(max(1, int(graph_layers)))
        ])
        self.out = nn.Sequential(
            nn.Linear(d_model * 4, d_model), nn.LayerNorm(d_model), nn.GELU(),
            nn.Dropout(dropout),
        )
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.rgb_position, std=0.02)
        nn.init.normal_(self.event_position, std=0.02)

    @staticmethod
    def masked_mean(value, mask):
        weight = mask.unsqueeze(-1).to(value.dtype)
        return (value * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)

    def forward(self, rgb_map, event_map, rgb_ids, rgb_mask, event_ids, event_mask):
        batch = rgb_map.size(0)
        rgb = deterministic_grid_pool2d(rgb_map, self.grid_size)
        event = deterministic_grid_pool2d(event_map, self.grid_size)
        rgb = self.rgb_proj(rgb.flatten(2).transpose(1, 2)) + self.rgb_position
        event = self.event_proj(event.flatten(2).transpose(1, 2)) + self.event_position
        rgb_au = self.rgb_au_encoder(rgb_ids, rgb_mask)
        event_au = self.event_au_encoder(event_ids, event_mask)
        device = rgb_map.device
        nodes = torch.cat([
            self.cls_token.expand(batch, -1, -1), rgb, event, rgb_au, event_au,
        ], dim=1)
        masks = torch.cat([
            torch.ones(batch, 1, dtype=torch.bool, device=device),
            torch.ones(batch, self.num_visual_tokens, dtype=torch.bool, device=device),
            torch.ones(batch, self.num_visual_tokens, dtype=torch.bool, device=device),
            rgb_mask.bool(), event_mask.bool(),
        ], dim=1)
        types = torch.cat([
            torch.zeros(batch, 1, dtype=torch.long, device=device),
            torch.ones(batch, self.num_visual_tokens, dtype=torch.long, device=device),
            torch.full((batch, self.num_visual_tokens), 2, dtype=torch.long, device=device),
            torch.full_like(rgb_ids, 3), torch.full_like(event_ids, 4),
        ], dim=1)
        nodes = (nodes + self.node_type[0][types]) * masks.unsqueeze(-1).to(nodes.dtype)
        for layer in self.layers:
            nodes = layer(nodes, masks, types)
        rgb_start, rgb_end = 1, 1 + self.num_visual_tokens
        event_start, event_end = rgb_end, rgb_end + self.num_visual_tokens
        rgb_au_start, event_au_start = event_end, event_end + rgb_ids.size(1)
        rgb_summary = nodes[:, rgb_start:rgb_end].mean(dim=1)
        event_summary = nodes[:, event_start:event_end].mean(dim=1)
        au_summary = self.masked_mean(
            torch.cat([nodes[:, rgb_au_start:event_au_start], nodes[:, event_au_start:]], dim=1),
            torch.cat([rgb_mask.bool(), event_mask.bool()], dim=1),
        )
        return self.out(torch.cat([nodes[:, 0], rgb_summary, event_summary, au_summary], dim=-1))


class SimpleFusionCore(nn.Module):
    def __init__(self, vocab_size, dropout=0.1):
        super().__init__()
        self.event_cnn = nn.Sequential(
            nn.Conv2d(32, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128), nn.GELU(), nn.Dropout2d(p=0.1),
            nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128), nn.GELU(), nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(), nn.Dropout(p=dropout), nn.Linear(128, 256),
            nn.LayerNorm(256), nn.GELU(),
        )
        self.compat_rgb_proj = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.compat_rgb_au = AUVectorEncoder(vocab_size, 128, 256, dropout)
        self.compat_event_au = AUVectorEncoder(vocab_size, 128, 256, dropout)
        self.rgb_joint = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
        )
        self.event_joint = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
        )
        self.classifier = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, 6),
        )

    def forward(self, rgb_map, event_map, rgb_ids, rgb_mask, event_ids, event_mask):
        rgb = self.compat_rgb_proj(rgb_map.flatten(1))
        event = self.event_cnn(event_map)
        rgb_au = self.compat_rgb_au(rgb_ids, rgb_mask)
        event_au = self.compat_event_au(event_ids, event_mask)
        fused = self.fusion(torch.cat([
            self.rgb_joint(torch.cat([rgb, rgb_au], dim=-1)),
            self.event_joint(torch.cat([event, event_au], dim=-1)),
        ], dim=-1))
        return fused


class FormalFusionModel(nn.Module):
    def __init__(self, mode, au_vocab_size, dropout=0.1, graph_layers=2):
        super().__init__()
        self.mode = mode
        self.mmnet = MMNetFeatureExtractor()
        if mode == "simple_fusion":
            self.core = SimpleFusionCore(au_vocab_size, dropout)
        else:
            # The historical token-graph path initializes these compatibility
            # projections before the actual spatial graph head.
            self.compat_rgb_proj = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
            self.compat_event_proj = nn.Sequential(nn.Linear(32, 256), nn.LayerNorm(256), nn.GELU())
            self.compat_rgb_au = AUVectorEncoder(au_vocab_size, 128, 256, dropout)
            self.compat_event_au = AUVectorEncoder(au_vocab_size, 128, 256, dropout)
            self.compat_rgb_joint = nn.Sequential(
                nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
            )
            self.compat_event_joint = nn.Sequential(
                nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
            )
            self.core = SpatialTokenGraphFusionHead(
                vocab_size=au_vocab_size, graph_layers=graph_layers, dropout=dropout
            )
            self.compat_fusion = nn.Sequential(
                nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout)
            )
            self.compat_classifier = nn.Sequential(
                nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 6)
            )
        self.mmnet_classifier = nn.Linear(5, 6)
        self.rgb_anchor_classifier = nn.Linear(5 + 256, 6)
        self.rgb_delta_classifier = nn.Linear(256, 6)
        nn.init.zeros_(self.rgb_anchor_classifier.weight)
        nn.init.zeros_(self.rgb_anchor_classifier.bias)
        nn.init.zeros_(self.rgb_delta_classifier.weight)
        nn.init.zeros_(self.rgb_delta_classifier.bias)
        for parameter in self.mmnet.parameters():
            parameter.requires_grad = False
        for parameter in self.mmnet_classifier.parameters():
            parameter.requires_grad = False
        self.mmnet.eval()

    def load_fold_mmnet(self, checkpoint):
        state = clean_state(checkpoint)
        feature_state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        message = self.mmnet.load_state_dict(feature_state, strict=False)
        if message.missing_keys or message.unexpected_keys:
            raise RuntimeError(
                f"MMNet feature checkpoint mismatch: missing={message.missing_keys} "
                f"unexpected={message.unexpected_keys}"
            )
        if state["fc.weight"].shape != self.mmnet_classifier.weight.shape:
            raise RuntimeError("MMNet classifier shape mismatch")
        with torch.no_grad():
            self.mmnet_classifier.weight.copy_(state["fc.weight"])
            self.mmnet_classifier.bias.copy_(state["fc.bias"])
            self.rgb_anchor_classifier.weight[:, :5].copy_(state["fc.weight"])
            self.rgb_anchor_classifier.bias.copy_(state["fc.bias"])

    def forward(self, rgb_flow, event_tensor, rgb_ids, rgb_mask, event_ids, event_mask):
        with torch.no_grad():
            rgb_map, rgb_fc5 = self.mmnet.forward_map_and_fc5(rgb_flow[:, 0], rgb_flow[:, -1])
        event_map = event_tensor.reshape(
            event_tensor.size(0), event_tensor.size(1) * event_tensor.size(2),
            event_tensor.size(3), event_tensor.size(4),
        )
        if self.mode == "simple_fusion":
            fused = self.core(
                F.adaptive_avg_pool2d(rgb_map, (1, 1)), event_map,
                rgb_ids, rgb_mask, event_ids, event_mask,
            )
        else:
            fused = self.core(
                rgb_map, event_map, rgb_ids, rgb_mask, event_ids, event_mask
            )
        return self.rgb_anchor_classifier(torch.cat([rgb_fc5, fused], dim=-1))


