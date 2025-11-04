import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict


# ---------------------------------------------------
# 1. CNN Feature Extractor (Image Pathway)
# ---------------------------------------------------
class ImageEncoder(nn.Module):
    """
    Encodes images using a pre-trained CNN and projects features to a fixed dimension.
    Supports ResNet50, DenseNet121, EfficientNet-B0.
    """

    def __init__(self, model_name: str = 'resnet50', pretrained: bool = True, output_dim: int = 512):
        super().__init__()

        if model_name == 'resnet50':
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            )
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()

        elif model_name == 'densenet121':
            self.backbone = models.densenet121(
                weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            )
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()

        elif model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(
                weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            )
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()

        else:
            raise NotImplementedError(f"Model '{model_name}' not supported.")

        self.projection = nn.Linear(in_features, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.projection(features)


# ---------------------------------------------------
# 2. MLP Feature Extractor (Tabular Pathway)
# ---------------------------------------------------
class TabularEncoder(nn.Module):
    """
    Encodes tabular data using a multi-layer perceptron (MLP) with batch norm and dropout.
    Projects to the same feature space as the image encoder.
    """

    def __init__(self, input_dim: int, output_dim: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.5)
        )
        self.projection = nn.Sequential(
            nn.Linear(32, 128), nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.mlp(x))


# ---------------------------------------------------
# 3. Mixture-of-Experts (MoE) Classification Head
# ---------------------------------------------------
class MoEHead(nn.Module):
    """
    Mixture-of-Experts classification head.
    Combines multiple expert predictions with a learned gating network.
    """

    def __init__(self, input_dim: int, num_classes: int, num_experts: int = 3, entropy_lambda: float = 0.01):
        super().__init__()
        self.num_experts = num_experts
        self.entropy_lambda = entropy_lambda

        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                          nn.Linear(64, num_classes)),
            nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
                          nn.Linear(32, num_classes)),
            nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                          nn.Linear(128, num_classes))
        ])

        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, num_experts)
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        gating_weights = F.softmax(self.gating_network(x), dim=1)  # (B, E)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)  # (B, E, C)

        weighted_outputs = gating_weights.unsqueeze(-1) * expert_outputs
        logits = weighted_outputs.sum(dim=1)  # (B, C)

        # Regularization loss
        entropy = -torch.mean(torch.sum(gating_weights * torch.log(gating_weights + 1e-8), dim=1))
        reg_loss = self.entropy_lambda * entropy

        return {"logits": logits, "reg_loss": reg_loss}


# ---------------------------------------------------
# 4. Multi-Modal Framework (Encoders + Fusion + MoE)
# ---------------------------------------------------
class MultiModalFramework(nn.Module):
    """
    Full multi-modal model: encodes image & tabular data, fuses with cross-attention or concat,
    and predicts with a Mixture-of-Experts classification head.
    """

    def __init__(self, tabular_input_dim: int, num_classes: int, cnn_model_name: str = 'resnet50',
                 feature_dim: int = 512, fusion: str = "cross_attention"):
        super().__init__()
        self.fusion = fusion
        self.image_encoder = ImageEncoder(model_name=cnn_model_name, output_dim=feature_dim)
        self.tabular_encoder = TabularEncoder(input_dim=tabular_input_dim, output_dim=feature_dim)

        if fusion == "cross_attention":
            self.attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=8, batch_first=True)
            self.norm1 = nn.LayerNorm(feature_dim)
            self.norm2 = nn.LayerNorm(feature_dim)
        elif fusion == "concat":
            self.concat_fc = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.ReLU(),
                nn.Dropout(0.3)
            )
        else:
            raise ValueError("Fusion must be either 'cross_attention' or 'concat'.")

        self.dropout = nn.Dropout(0.3)
        self.moe_head = MoEHead(input_dim=feature_dim, num_classes=num_classes)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image_features = self.image_encoder(batch["image"])
        tabular_features = self.tabular_encoder(batch["tabular"])

        if self.fusion == "cross_attention":
            img_seq, tab_seq = image_features.unsqueeze(1), tabular_features.unsqueeze(1)
            fused, _ = self.attention(self.norm1(tab_seq), self.norm1(img_seq), self.norm1(img_seq))
            fused = self.norm2(fused.squeeze(1) + tabular_features)
        else:  # concat fusion
            fused = self.concat_fc(torch.cat([image_features, tabular_features], dim=1))

        fused = self.dropout(fused)
        outputs = self.moe_head(fused)

        # Add probabilities for easier inference
        outputs["probs"] = F.softmax(outputs["logits"], dim=1)
        return outputs

