"""
Attention-Guided CNN-Transformer Hybrid Model
for Chinese Painting Emotion Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """
    Stochastic Depth (Drop Path) implementation
    As described in manuscript equation (14)
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class SpatialAttention(nn.Module):
    """Spatial attention module"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(x_cat))
        return x * attention


class ChannelAttention(nn.Module):
    """Channel attention module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention


class CrossAttention(nn.Module):
    """Cross-attention between CNN and Transformer features"""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context):
        B, N, C = x.shape

        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.k(context).reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(context).reshape(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        return x


class TransformerEncoder(nn.Module):
    """
    Vision Transformer Encoder with Stochastic Depth

    As described in manuscript, implements stochastic depth with
    survival probability linearly decreasing from 1.0 to 0.8
    """
    def __init__(self, dim=768, depth=12, heads=12, mlp_dim=3072, dropout=0.1,
                 drop_path_rate=0.2):
        super().__init__()
        self.layers = nn.ModuleList([])

        # Linearly decreasing drop path rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        for i in range(depth):
            self.layers.append(nn.ModuleList([
                nn.LayerNorm(dim),
                nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
                nn.LayerNorm(dim),
                nn.Sequential(
                    nn.Linear(dim, mlp_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(mlp_dim, dim),
                    nn.Dropout(dropout)
                ),
                DropPath(dpr[i]) if dpr[i] > 0. else nn.Identity()
            ]))

    def forward(self, x):
        for norm1, attn, norm2, mlp, drop_path in self.layers:
            # Self-attention with drop path
            attn_out = attn(norm1(x), norm1(x), norm1(x))[0]
            x = x + drop_path(attn_out)

            # MLP with drop path
            mlp_out = mlp(norm2(x))
            x = x + drop_path(mlp_out)

        return x


class AttentionGuidedCNNTransformer(nn.Module):
    """
    Attention-Guided CNN-Transformer Hybrid Model
    for Chinese Painting Emotion Classification

    As described in the manuscript, this model employs:
    - Multi-scale CNN stem with parallel dilated convolutions
    - Modified ResNet-50 backbone for local feature extraction
    - Vision Transformer for global context modeling
    - Attention-guided fusion module
    """
    def __init__(self, num_classes=7, img_size=448, patch_size=16,
                 cnn_backbone='resnet50', transformer_dim=768,
                 transformer_depth=12, transformer_heads=12):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # CNN Branch (Modified ResNet backbone with multi-scale stem)
        if cnn_backbone == 'resnet50':
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            cnn_dim = 2048
        elif cnn_backbone == 'resnet101':
            resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
            cnn_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {cnn_backbone}")

        # Multi-scale CNN stem (as described in manuscript)
        # Three parallel 3x3 convolutions with dilation rates d=1, 2, 3
        # to capture multi-scale brushwork patterns
        self.multi_scale_stem = nn.ModuleList([
            nn.Conv2d(transformer_dim, 256, kernel_size=3, padding=1, dilation=1),
            nn.Conv2d(transformer_dim, 256, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(transformer_dim, 256, kernel_size=3, padding=3, dilation=3)
        ])
        self.stem_bn = nn.BatchNorm2d(768)  # 256 * 3 = 768
        self.stem_relu = nn.ReLU(inplace=True)

        # Projection to match ResNet input channels
        self.stem_proj = nn.Conv2d(768, 64, kernel_size=1)

        # Remove first conv layer and use ResNet blocks starting from layer1
        # This allows us to use our custom multi-scale stem
        self.cnn_features = nn.Sequential(
            *list(resnet.children())[4:-2]  # Skip conv1, bn1, relu, maxpool; keep layer1-4
        )

        # Additional projection before multi-scale stem
        self.pre_stem_proj = nn.Conv2d(3, transformer_dim, kernel_size=patch_size, stride=patch_size)

        # Attention modules for CNN features
        self.spatial_attention = SpatialAttention()
        self.channel_attention = ChannelAttention(cnn_dim)

        # Transformer Branch
        self.patch_embed = nn.Conv2d(3, transformer_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, transformer_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, transformer_dim))

        self.transformer = TransformerEncoder(
            dim=transformer_dim,
            depth=transformer_depth,
            heads=transformer_heads,
            mlp_dim=transformer_dim * 4,
            drop_path_rate=0.2  # 1.0 - 0.8 = 0.2 as in manuscript
        )

        # Cross-attention for feature fusion
        self.cnn_proj = nn.Linear(cnn_dim, 1024)  # Project to 1024 as in manuscript
        self.trans_proj = nn.Linear(transformer_dim, 1024)  # Project transformer to 1024
        self.cross_attention = CrossAttention(1024, num_heads=8)

        # Adaptive gating fusion as in manuscript equation (9):
        # F_fused = alpha * F_cnn + (1 - alpha) * F_trans
        # alpha = sigmoid(W_g * [F_cnn; F_trans])
        self.gate = nn.Sequential(
            nn.Linear(1024 * 2, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),
            nn.Sigmoid()
        )

        # Classification head (1024-dimensional fused features as in manuscript)
        self.norm = nn.LayerNorm(1024)
        self.classifier = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.GELU(),
            nn.Dropout(0.3),  # As specified in manuscript
            nn.Linear(1024, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform (as in manuscript)"""
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Initialize classification head
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        # Initialize multi-scale stem
        for conv in self.multi_scale_stem:
            nn.init.xavier_uniform_(conv.weight, gain=1.0)
            if conv.bias is not None:
                nn.init.constant_(conv.bias, 0)

    def forward(self, x, return_features=False):
        B = x.shape[0]

        # CNN Branch with multi-scale stem
        # First, create patch embeddings for multi-scale processing
        x_patches_cnn = self.pre_stem_proj(x)  # [B, 768, 28, 28]

        # Apply multi-scale convolutions with different dilation rates
        multi_scale_feats = []
        for conv in self.multi_scale_stem:
            multi_scale_feats.append(conv(x_patches_cnn))

        # Concatenate multi-scale features
        ms_feat = torch.cat(multi_scale_feats, dim=1)  # [B, 768, 28, 28]
        ms_feat = self.stem_bn(ms_feat)
        ms_feat = self.stem_relu(ms_feat)

        # Project to ResNet input dimensions and upsample
        ms_feat = self.stem_proj(ms_feat)  # [B, 64, 28, 28]
        ms_feat = F.interpolate(ms_feat, size=(56, 56), mode='bilinear', align_corners=False)

        # Pass through ResNet blocks
        cnn_feat = self.cnn_features(ms_feat)  # [B, 2048, 14, 14]
        cnn_feat = self.channel_attention(cnn_feat)
        cnn_feat = self.spatial_attention(cnn_feat)

        # Global average pooling for CNN features
        cnn_feat_pooled = F.adaptive_avg_pool2d(cnn_feat, (1, 1)).flatten(1)  # [B, 2048]
        cnn_feat_proj = self.cnn_proj(cnn_feat_pooled).unsqueeze(1)  # [B, 1, 1024]

        # Transformer Branch
        x_patches = self.patch_embed(x)  # [B, 768, 28, 28]
        x_patches = x_patches.flatten(2).transpose(1, 2)  # [B, 784, 768]

        # Add cls token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_patches = torch.cat([cls_tokens, x_patches], dim=1)  # [B, 785, 768]

        # Add positional embedding
        x_patches = x_patches + self.pos_embedding

        # Transformer encoding
        transformer_feat = self.transformer(x_patches)  # [B, 785, 768]

        # Project transformer features to 1024 dimensions
        cls_feat = transformer_feat[:, 0:1, :]  # [B, 1, 768]
        trans_feat_proj = self.trans_proj(cls_feat.squeeze(1)).unsqueeze(1)  # [B, 1, 1024]

        # Cross-attention fusion
        cross_feat = self.cross_attention(trans_feat_proj, cnn_feat_proj)  # [B, 1, 1024]

        # Adaptive gating fusion (manuscript equation 9)
        cnn_flat = cnn_feat_proj.squeeze(1)      # [B, 1024]
        trans_flat = trans_feat_proj.squeeze(1)   # [B, 1024]
        alpha = self.gate(torch.cat([cnn_flat, trans_flat], dim=1))  # [B, 1024]
        fused_feat = alpha * cnn_flat + (1 - alpha) * cross_feat.squeeze(1)  # [B, 1024]

        # Normalize features
        features = self.norm(fused_feat)  # [B, 1024]

        # Classification
        logits = self.classifier(features)  # [B, num_classes]

        if return_features:
            return logits, features
        return logits

    def get_attention_maps(self, x):
        """Extract attention maps for visualization"""
        with torch.no_grad():
            # Process through multi-scale stem
            x_patches_cnn = self.pre_stem_proj(x)
            multi_scale_feats = [conv(x_patches_cnn) for conv in self.multi_scale_stem]
            ms_feat = torch.cat(multi_scale_feats, dim=1)
            ms_feat = self.stem_relu(self.stem_bn(ms_feat))
            ms_feat = self.stem_proj(ms_feat)
            ms_feat = F.interpolate(ms_feat, size=(56, 56), mode='bilinear', align_corners=False)

            # CNN features
            cnn_feat = self.cnn_features(ms_feat)

            # Spatial attention map
            spatial_attn = self.spatial_attention.conv(
                torch.cat([
                    torch.mean(cnn_feat, dim=1, keepdim=True),
                    torch.max(cnn_feat, dim=1, keepdim=True)[0]
                ], dim=1)
            )

            return {
                'spatial_attention': spatial_attn,
                'cnn_features': cnn_feat
            }


def create_model(num_classes=7, img_size=448, **kwargs):
    """Factory function to create model"""
    model = AttentionGuidedCNNTransformer(
        num_classes=num_classes,
        img_size=img_size,
        **kwargs
    )
    return model


if __name__ == '__main__':
    # Test model
    model = create_model()
    x = torch.randn(2, 3, 448, 448)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
