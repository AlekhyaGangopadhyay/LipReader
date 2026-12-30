"""Offline M3 predictions for one silent GRID video. Uses the shared GRID cropper."""
import argparse
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from grid_infer import FPS, HEIGHT, WIDTH, VOCAB, decode, normalize, read_video


class MultiScaleBlock(nn.Module):
    """Residual block on [batch, frames, features]. Each branch preserves time."""
    def __init__(self, channels, kernels, dilation, branch_channels, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.branches = nn.ModuleList([
            nn.Conv1d(channels, branch_channels, k, dilation=dilation,
                      padding=dilation * (k // 2), bias=False)
            for k in kernels
        ])
        self.fuse = nn.Sequential(nn.GELU(), nn.Conv1d(len(kernels)*branch_channels, channels, 1),
                                  nn.Dropout(dropout))

    def forward(self, x):
        z = self.norm(x).transpose(1, 2)
        merged = torch.cat([branch(z) for branch in self.branches], dim=1)
        return x + self.fuse(merged).transpose(1, 2)


class M3(nn.Module):
    def __init__(self, spec):
        super().__init__()
        net = models.resnet18(weights=None)
        self.stem = nn.Conv3d(1, 64, (3, 7, 7), (1, 2, 2), (0, 3, 3), bias=False)
        self.body = nn.Sequential(net.bn1, net.relu, net.maxpool, net.layer1, net.layer2,
                                  net.layer3, net.layer4, net.avgpool, nn.Flatten())
        self.project = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU())
        self.temporal = nn.Sequential(*[
            MultiScaleBlock(256, spec["kernels"], d, spec["branch_channels"], 0.)
            for d in spec["dilations"]
        ])
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, len(VOCAB)))

    def forward(self, x):
        z = self.stem(F.pad(x, (0, 0, 0, 0, 2, 0)).unsqueeze(1)).transpose(1, 2)
        feats = self.project(self.body(z.flatten(0, 1))).reshape(*x.shape[:2], 256)
        return self.head(self.temporal(feats))


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["arch"] != "mstcn" or ck["vocab"] != VOCAB or ck["geometry"] != [FPS, HEIGHT, WIDTH]:
        raise ValueError("Expected an M3 GRID checkpoint")
    model = M3(ck["tcn"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["fixed"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--box", type=float, nargs=4, help="Override fractional x y width height")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model, fixed = load_model(args.checkpoint)
    frames = read_video(args.video, args.box or fixed)
    logits = model(normalize(torch.from_numpy(frames))[None])
    print(decode(logits[0].argmax(-1).tolist()) or "(blank)")


if __name__ == "__main__":
    main()
