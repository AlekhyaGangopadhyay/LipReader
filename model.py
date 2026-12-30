"""
Shared model architectures for Lip2Speech (3D-Conv Spatio-Temporal Stem + ResNet-34/50 + Sequence Decoders).

Designed so that:
1. Training runs on Kaggle GPU with AMP mixed precision.
2. Inference runs locally on a CPU-only laptop with single-frame/3-frame rolling feature caching
   and optional dynamic INT8 quantization for real-time webcam lip reading.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# Index 0 is reserved for CTC <blank>
CTC_BLANK_IDX = 0

GRID_WORDS: List[str] = [
    "sil", "bin", "lay", "place", "set", "blue", "green", "red", "white",
    "at", "by", "in", "with", "a", "b", "c", "d", "e", "f", "g", "h",
    "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u",
    "v", "x", "y", "z", "zero", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "again", "now", "please",
]

CTC_VOCAB: List[str] = ["<blank>"] + GRID_WORDS
WORD_TO_IX: Dict[str, int] = {w: i for i, w in enumerate(CTC_VOCAB)}
IX_TO_WORD: Dict[int, str] = {i: w for i, w in enumerate(CTC_VOCAB)}
NUM_CTC_CLASSES: int = len(CTC_VOCAB)


class ResNetLipEncoder(nn.Module):
    """
    Spatio-temporal visual lip encoder:
    - Optional 3D-Conv stem (3x5x5) to capture short-term lip velocity/motion across adjacent frames.
    - ResNet-50 (heavyweight, 2048-d) or ResNet-34 (balanced, 512-d) spatial backbone.
    - Linear + LayerNorm + GELU projection to 512-d per-frame embeddings.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        embed_dim: int = 512,
        pretrained: bool = True,
        unfreeze_from: str = "layer3",
        use_3d_stem: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.use_3d_stem = use_3d_stem
        self.embed_dim = embed_dim

        loaded_pretrained = False
        if self.backbone_name == "resnet50":
            try:
                weights = models.ResNet50_Weights.DEFAULT if pretrained else None
                backbone = models.resnet50(weights=weights)
                loaded_pretrained = pretrained
            except Exception as exc:
                print(f"[Warning] Could not load pretrained ResNet50 ({exc}); using random init.")
                backbone = models.resnet50(weights=None)
            feat_dim = 2048
        elif self.backbone_name == "resnet34":
            try:
                weights = models.ResNet34_Weights.DEFAULT if pretrained else None
                backbone = models.resnet34(weights=weights)
                loaded_pretrained = pretrained
            except Exception as exc:
                print(f"[Warning] Could not load pretrained ResNet34 ({exc}); using random init.")
                backbone = models.resnet34(weights=None)
            feat_dim = 512
        else:
            raise ValueError(f"Unsupported backbone '{backbone_name}'. Use 'resnet50' or 'resnet34'.")
        if pretrained and not loaded_pretrained:
            unfreeze_from = "stem"

        if use_3d_stem:
            self.stem = nn.Sequential(
                nn.Conv3d(3, 64, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            )
        else:
            self.stem = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
            )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool

        self.proj = nn.Sequential(
            nn.Linear(feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self._configure_freezing(unfreeze_from)

    def _configure_freezing(self, unfreeze_from: str) -> None:
        stages = ["stem", "layer1", "layer2", "layer3", "layer4"]
        if unfreeze_from == "none":
            cutoff = len(stages)
        elif unfreeze_from in stages:
            cutoff = stages.index(unfreeze_from)
        else:
            cutoff = 0

        for idx, name in enumerate(stages):
            module = getattr(self, name)
            # Always train 3D stem since it is randomly initialized
            trainable = (idx >= cutoff) or (name == "stem" and self.use_3d_stem)
            for param in module.parameters():
                param.requires_grad = trainable

    def _forward_2d_backbone(self, stem_out: torch.Tensor) -> torch.Tensor:
        x = self.layer1(stem_out)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.proj(x)

    def encode_single_frame(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode single step for streaming:
        - If use_3d_stem=False: accepts (B, C, H, W) -> (B, embed_dim)
        - If use_3d_stem=True:  accepts (B, 3_frames, C, H, W) or (B, C, H, W) (padded x3) -> (B, embed_dim)
        """
        if not self.use_3d_stem:
            return self._forward_2d_backbone(self.stem(x))

        if x.dim() == 4:
            # Duplicate single frame into a 3-frame mini-window if caller passed (B, C, H, W)
            x = x.unsqueeze(1).repeat(1, 3, 1, 1, 1)
        # x: (B, 3, C, H, W) -> (B, C, 3, H, W)
        x_3d = x.permute(0, 2, 1, 3, 4)
        stem_out = self.stem(x_3d)[:, :, 1, :, :]  # Center timestep (B, 64, 28, 28)
        return self._forward_2d_backbone(stem_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode video clips: (B, T, C, H, W) -> (B, T, embed_dim)."""
        b, t, c, h, w = x.shape
        if self.use_3d_stem:
            x_3d = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
            stem_out = self.stem(x_3d)        # (B, 64, T, 28, 28)
            stem_2d = stem_out.permute(0, 2, 1, 3, 4).reshape(b * t, 64, stem_out.size(3), stem_out.size(4))
        else:
            stem_2d = self.stem(x.reshape(b * t, c, h, w))
        feats = self._forward_2d_backbone(stem_2d)
        return feats.reshape(b, t, self.embed_dim)


# Backward-compatible alias
ResNet50LipEncoder = ResNetLipEncoder


class BiLSTMSeqDecoder(nn.Module):
    """2-layer Bidirectional LSTM sequence decoder for CTC lip reading."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = NUM_CTC_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(feats)
        out = self.norm(out)
        return self.fc(out)


class GRUSeqDecoder(nn.Module):
    """Streaming-friendly 2-layer Unidirectional GRU sequence decoder for CTC lip reading."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 384,
        num_layers: int = 2,
        num_classes: int = NUM_CTC_CLASSES,
        bidirectional: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.bidirectional = bidirectional
        self.rnn = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.norm = nn.LayerNorm(out_dim)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(
        self,
        feats: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out, next_hidden = self.rnn(feats, hidden)
        out = self.norm(out)
        return self.fc(out), next_hidden

    def forward_step(
        self,
        feat_t: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-frame causal streaming step: (B, D) -> (B, num_classes), next_hidden."""
        if feat_t.dim() == 2:
            feat_t = feat_t.unsqueeze(1)
        logits, next_hidden = self.forward(feat_t, hidden)
        return logits.squeeze(1), next_hidden


class FewShotPrototypicalDecoder(nn.Module):
    """
    Temporal GRU + Attention Pooling -> L2-normalized clip embedding for
    Few-Shot Prototypical Learning (N-way K-shot word/speaker adaptation).
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        embed_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, embed_dim),
        )
        self.scale = nn.Parameter(torch.tensor(16.0))

    def forward_embedding(self, feats: torch.Tensor) -> torch.Tensor:
        seq_out, _ = self.gru(feats)
        weights = F.softmax(self.attn(seq_out), dim=1)
        pooled = (seq_out * weights).sum(dim=1)
        emb = self.head(pooled)
        return F.normalize(emb, p=2, dim=-1)

    def forward_episode(
        self,
        support_feats: torch.Tensor,
        support_labels: torch.Tensor,
        query_feats: torch.Tensor,
        n_way: int,
    ) -> torch.Tensor:
        support_emb = self.forward_embedding(support_feats)
        query_emb = self.forward_embedding(query_feats)

        prototypes = []
        for c in range(n_way):
            mask = support_labels == c
            proto = support_emb[mask].mean(dim=0)
            prototypes.append(F.normalize(proto, p=2, dim=-1))
        proto_matrix = torch.stack(prototypes, dim=0)
        return self.scale * torch.matmul(query_emb, proto_matrix.t())


class Lip2SpeechModel(nn.Module):
    """Unified wrapper pairing 3D-Stem + ResNet-34/50 with BiLSTM, GRU, or FewShot decoder."""

    def __init__(
        self,
        arch: str = "gru",
        backbone_name: str = "resnet50",
        num_classes: int = NUM_CTC_CLASSES,
        pretrained_cnn: bool = True,
        unfreeze_from: str = "layer3",
        use_3d_stem: bool = True,
    ) -> None:
        super().__init__()
        self.arch = arch.lower()
        self.backbone_name = backbone_name.lower()
        self.use_3d_stem = use_3d_stem
        self.encoder = ResNetLipEncoder(
            backbone_name=self.backbone_name,
            embed_dim=512,
            pretrained=pretrained_cnn,
            unfreeze_from=unfreeze_from,
            use_3d_stem=use_3d_stem,
        )
        if self.arch == "bilstm":
            self.decoder = BiLSTMSeqDecoder(input_dim=512, num_classes=num_classes)
        elif self.arch == "gru":
            self.decoder = GRUSeqDecoder(input_dim=512, num_classes=num_classes, bidirectional=False)
        elif self.arch == "fewshot":
            self.decoder = FewShotPrototypicalDecoder(input_dim=512)
        else:
            raise ValueError(f"Unknown arch '{arch}'. Expected 'bilstm', 'gru', or 'fewshot'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        if self.arch == "gru":
            logits, _ = self.decoder(feats)
            return logits
        if self.arch == "fewshot":
            return self.decoder.forward_embedding(feats)
        return self.decoder(feats)

    def decode_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        if self.arch == "gru":
            logits, _ = self.decoder(feats)
            return logits
        if self.arch == "fewshot":
            return self.decoder.forward_embedding(feats)
        return self.decoder(feats)


def ctc_greedy_decode(
    logits: torch.Tensor,
    ix_to_word: Dict[int, str] = IX_TO_WORD,
    blank_idx: int = CTC_BLANK_IDX,
) -> List[str]:
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    preds = torch.argmax(logits, dim=-1).cpu().tolist()
    decoded_batch: List[str] = []
    for seq in preds:
        words: List[str] = []
        prev = None
        for idx in seq:
            if idx != blank_idx and idx != prev:
                w = ix_to_word.get(idx, "")
                if w and w not in ("<blank>", "sil", "sp"):
                    words.append(w)
            prev = idx
        decoded_batch.append(" ".join(words))
    return decoded_batch


def quantize_for_cpu(model: nn.Module) -> nn.Module:
    model_cpu = model.to("cpu").eval()
    return torch.ao.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear, nn.LSTM, nn.GRU},
        dtype=torch.qint8,
    )


def save_model_config(path: str | Path, extra: Optional[dict] = None) -> None:
    cfg = {
        "img_size": 112,
        "max_frames": 50,
        "ctc_blank_idx": CTC_BLANK_IDX,
        "vocab": CTC_VOCAB,
        "num_ctc_classes": NUM_CTC_CLASSES,
        "cnn_backbone": "resnet50",
        "use_3d_stem": True,
    }
    if extra:
        cfg.update(extra)
    Path(path).write_text(json.dumps(cfg, indent=2), encoding="utf-8")
