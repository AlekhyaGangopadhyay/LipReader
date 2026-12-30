"""Video-only GRID model and CPU inference. Run python grid_infer.py --help."""
from pathlib import Path
import argparse
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

FPS, FRAMES, HEIGHT, WIDTH = 25, 75, 48, 96
SLOTS = [
    "bin lay place set".split(), "blue green red white".split(),
    "at by in with".split(), list("abcdefghijklmnopqrstuvxyz"),
    "zero one two three four five six seven eight nine".split(),
    "again now please soon".split(),
]
VOCAB = ["<blank>"] + [w for slot in SLOTS for w in slot]
assert len(set(VOCAB)) == len(VOCAB) == 52
WORD_ID = {w: i for i, w in enumerate(VOCAB)}


class MouthCrop:
    """One tracker per utterance. A manual box uses fractional x, y, width, height."""
    def __init__(self, fixed=None):
        self.fixed = fixed
        self.box = None
        self.index = 0
        self.last_detection = None
        if fixed is None:
            self.face = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if self.face.empty():
                raise RuntimeError("OpenCV face cascade unavailable")

    def __call__(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if self.fixed is not None:
            self.box = np.array(self.fixed) * [w, h, w, h]
        elif self.box is None or self.index % 12 == 0:
            scale = min(1., 320 / max(w, h))
            view = cv2.resize(gray, None, fx=scale, fy=scale)
            faces = self.face.detectMultiScale(cv2.equalizeHist(view), 1.12, 4, minSize=(40, 40))
            if len(faces):
                self.last_detection = self.index
                x, y, a, b = np.array(max(faces, key=lambda r: r[2]*r[3])) / scale
                box = np.array([x + .18*a, y + .59*b, .64*a, .32*b])
                self.box = box if self.box is None else .6*self.box + .4*box
        self.index += 1
        if self.box is None:
            return None
        x, y, a, b = np.rint(self.box).astype(int)
        roi = gray[max(0, y):min(h, y+b), max(0, x):min(w, x+a)]
        if roi.size == 0:
            raise ValueError("Empty crop. Check box coordinates")
        return cv2.resize(roi, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def normalize(x):
    # No temporal mean or variance from future frames.
    return (x.float() / 255. - .45) / .225


def read_video(path, fixed=None):
    cap = cv2.VideoCapture(str(path))
    tracker = MouthCrop(fixed)
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(tracker(frame))
    finally:
        cap.release()
    if not frames or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video or FPS")
    if frames[min(4, len(frames)-1)] is None:
        raise ValueError("No face in first five frames. Inspect crops or use fixed box")
    # Initial missing faces are neutral grey. Never substitute an entirely blank clip.
    grey = np.full((HEIGHT, WIDTH), 115, dtype=np.uint8)
    frames = np.stack([grey if f is None else f for f in frames])
    if abs(fps - FPS) > .01:
        count = max(1, round(len(frames)*FPS/fps))
        frames = frames[np.minimum((np.arange(count)*fps/FPS).astype(int), len(frames)-1)]
    return frames


class GridNet(nn.Module):
    def __init__(self, arch, weights=None):
        super().__init__()
        if arch not in ("gru", "bilstm"):
            raise ValueError(arch)
        self.arch = arch
        net = models.resnet18(weights=weights)
        # A causal three-frame stem replaces conv1. Preserve the 2D response
        # on static grayscale input when starting from ImageNet weights.
        self.stem = nn.Conv3d(1, 64, (3, 7, 7), (1, 2, 2), (0, 3, 3), bias=False)
        if weights is not None:
            with torch.no_grad():
                kernel = net.conv1.weight.sum(1, keepdim=True).unsqueeze(2)
                self.stem.weight.copy_(kernel.expand_as(self.stem.weight) / 3)
        self.body = nn.Sequential(net.bn1, net.relu, net.maxpool, net.layer1, net.layer2,
                                  net.layer3, net.layer4, net.avgpool, nn.Flatten())
        self.project = nn.Sequential(nn.Linear(512, 256), nn.LayerNorm(256),
                                     nn.GELU(), nn.Dropout(.2))
        if arch == "gru":
            self.rnn = nn.GRU(256, 256, 2, batch_first=True, dropout=.2)
        else:
            self.rnn = nn.LSTM(256, 128, 2, batch_first=True, dropout=.2, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, len(VOCAB)))

    def encode(self, padded):
        z = self.stem(padded.unsqueeze(1)).transpose(1, 2)
        batch, steps = z.shape[:2]
        feats = self.project(self.body(z.flatten(0, 1)))
        return feats.reshape(batch, steps, -1)

    def forward(self, x):
        z = self.encode(F.pad(x, (0, 0, 0, 0, 2, 0)))
        return self.head(self.rnn(z)[0])

    def stream(self, x, state=None):
        """x is [batch, new frames, height, width]. Reset state at utterance boundaries."""
        if self.training or self.arch != "gru":
            raise ValueError("Streaming requires the GRU in eval mode")
        tail, hidden = (x.new_zeros((len(x), 2, *x.shape[2:])), None) if state is None else state
        padded = torch.cat((tail, x), dim=1)
        z, hidden = self.rnn(self.encode(padded), hidden)
        return self.head(z), (padded[:, -2:].clone(), hidden)


def decode(ids):
    words, prev = [], 0
    for i in ids:
        if i and i != prev:
            words.append(VOCAB[i])
        prev = i
    return " ".join(words)


def load_model(path):
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item["vocab"] != VOCAB or item["geometry"] != [FPS, HEIGHT, WIDTH]:
        raise ValueError("Incompatible GRID checkpoint")
    model = GridNet(item["arch"])
    model.load_state_dict(item["model"])
    return model.eval(), item["fixed"]

@torch.inference_mode()
def camera(model, index, fixed):
    if model.arch != "gru":
        raise ValueError("Use the GRU for live video")
    cap = cv2.VideoCapture(index)
    try:
        cap.set(cv2.CAP_PROP_FPS, FPS)
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera")
        active, text = False, ""
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            now = time.perf_counter()
            if active:
                if start is None:
                    start = now
                # Sample the camera clock at 25 Hz. Repeat missed samples from the past.
                due = min(FRAMES, 1 + int((now-start)*FPS)) - len(ids)
                if due > 0:
                    crop = tracker(frame)
                    if crop is None and len(ids) >= 4:
                        active, text = False, "No face. Center face and press SPACE."
                    else:
                        if crop is None:
                            crop = np.full((HEIGHT, WIDTH), 115, np.uint8)
                        if previous is None:
                            previous = crop
                        batch = np.stack([previous]*(due-1) + [crop])
                        previous = crop
                        logits, state = model.stream(normalize(torch.from_numpy(batch))[None], state)
                        ids.extend(logits[0].argmax(-1).tolist())
                        text = decode(ids) or "(blank)"
                        repeated += due-1
                        if len(ids) == FRAMES:
                            active = False
                            print(text, "| repeated frames", repeated, "/", FRAMES)
            view = cv2.resize(frame, (800, 600))
            title = f"Reading {len(ids)}/{FRAMES}" if active else "SPACE: start 3 s   Q: quit"
            cv2.putText(view, title, (10, 32), 0, .7, (10, 250, 100), 2)
            cv2.putText(view, text, (10, 570), 0, .7, (10, 250, 100), 2)
            if active and previous is not None:
                view[45:45+HEIGHT, 10:10+WIDTH] = previous[..., None]
            cv2.imshow("GRID", view)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")):
                break
            if key == 32:
                tracker = MouthCrop(fixed)
                start, previous, state = None, None, None
                ids, active, text, repeated = [], True, "", 0
    finally:
        cap.release()
        cv2.destroyAllWindows()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description="Predict one GRID utterance from silent video")
    p.add_argument("checkpoint", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", type=Path)
    group.add_argument("--camera", type=int)
    p.add_argument("--box", type=float, nargs=4, help="Override normalized x y width height")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    model, fixed = load_model(args.checkpoint)
    if args.camera is not None:
        # A fixed GRID-camera crop is generally unsuitable for a laptop camera.
        camera(model, args.camera, args.box)
        return
    frames = read_video(args.video, args.box or fixed)
    x = normalize(torch.from_numpy(frames))[None]
    if len(frames) != FRAMES:
        print(f"Warning: {len(frames)} samples at 25 fps, trained on {FRAMES}")
    if model.arch == "gru":
        model.stream(x[:, :1])  # warm up
        times, ids, state = [], [], None
        for step in x.split(1, 1):
            t = time.perf_counter()
            logits, state = model.stream(step, state)
            ids.append(logits[0, 0].argmax().item())
            times.append(1000*(time.perf_counter()-t))
        print("CPU model only, ms/frame p50 and p95", np.round(np.percentile(times, [50, 95]), 2))
    else:
        ids = model(x)[0].argmax(-1).tolist()
    print(decode(ids) or "(blank)")


if __name__ == "__main__":
    main()
