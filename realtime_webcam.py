"""
Real-Time CPU Lip Reading & Speech Generation via Laptop Webcam.

Connects to the laptop's camera (or a local test video), extracts mouth ROIs
using OpenCV Haar Cascades (zero C++ compiler dependencies), encodes each new
frame ONCE with ResNet-50 into a rolling feature buffer, and decodes words
and sentences in real time using GRU (streaming), BiLSTM, or Few-Shot mode.

Usage:
    python realtime_webcam.py --arch gru
    python realtime_webcam.py --arch bilstm --quantize
    python realtime_webcam.py --arch fewshot
    python realtime_webcam.py --video sample.mpg --arch gru
    python realtime_webcam.py --benchmark-cpu
"""

from __future__ import annotations

import argparse
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from model import (
    IX_TO_WORD,
    Lip2SpeechModel,
    ctc_greedy_decode,
    quantize_for_cpu,
)

CKPT_DIR = Path(__file__).parent / "checkpoints"
IMG_SIZE = 112

VAL_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MouthDetector:
    """Haar-Cascade face/mouth detector with EMA box smoothing for stable webcam crops."""

    def __init__(self, ema_alpha: float = 0.45) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.ema_alpha = ema_alpha
        self.smooth_box: Optional[np.ndarray] = None

    def detect_and_crop(self, frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.25, minNeighbors=5, minSize=(80, 80))

        fh, fw, _ = frame.shape
        if len(faces) > 0:
            # Pick largest face
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            raw_box = np.array([
                int(x + w * 0.25),
                int(y + h * 0.65),
                int(w * 0.50),
                int(h * 0.25),
            ], dtype=np.float32)
            if self.smooth_box is None:
                self.smooth_box = raw_box
            else:
                self.smooth_box = self.ema_alpha * raw_box + (1.0 - self.ema_alpha) * self.smooth_box
            mx, my, mw, mh = self.smooth_box.astype(int)
        elif self.smooth_box is not None:
            mx, my, mw, mh = self.smooth_box.astype(int)
        else:
            mx, my, mw, mh = int(fw * 0.30), int(fh * 0.60), int(fw * 0.40), int(fh * 0.30)

        mx = max(0, min(mx, fw - 2))
        my = max(0, min(my, fh - 2))
        mw = max(2, min(mw, fw - mx))
        mh = max(2, min(mh, fh - my))

        crop = frame[my:my + mh, mx:mx + mw]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_resized = cv2.resize(crop_rgb, (IMG_SIZE, IMG_SIZE))
        return crop_resized, (mx, my, mw, mh)


def speak_async(text: str) -> None:
    """Speak text offline using pyttsx3 without blocking the webcam loop."""
    if not text.strip():
        return

    def _run() -> None:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 160)
            engine.say(text)
            engine.runAndWait()
        except Exception as exc:
            print(f"[TTS Warning] Could not synthesize speech: {exc}")

    threading.Thread(target=_run, daemon=True).start()


def load_local_model(arch: str, backbone: str, quantize: bool, use_3d_stem: bool = True) -> Lip2SpeechModel:
    ckpt_path = CKPT_DIR / f"{backbone}_{arch}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at '{ckpt_path}'.\n"
            "Please run lip2speech.ipynb on Kaggle, download 'lip2speech_kaggle_checkpoints.zip', "
            f"and extract its contents into '{CKPT_DIR}'."
        )

    model = Lip2SpeechModel(
        arch=arch,
        backbone_name=backbone,
        pretrained_cnn=False,
        use_3d_stem=use_3d_stem,
    ).to("cpu").eval()
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    if quantize:
        model = quantize_for_cpu(model)
    return model


def run_cpu_benchmark(quantize: bool, use_3d_stem: bool = True) -> None:
    print(f"\n=== Local Laptop CPU Benchmark (3D-Stem={use_3d_stem}, Quantize={quantize}) ===")
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    configs = [
        ("resnet34", "gru"),
        ("resnet50", "gru"),
        ("resnet50", "bilstm"),
        ("resnet50", "fewshot"),
    ]
    for backbone, arch in configs:
        try:
            m = load_local_model(arch, backbone, quantize=quantize, use_3d_stem=use_3d_stem)
            tag = "loaded"
        except FileNotFoundError:
            m = Lip2SpeechModel(
                arch=arch,
                backbone_name=backbone,
                pretrained_cnn=False,
                use_3d_stem=use_3d_stem,
            ).to("cpu").eval()
            if quantize:
                m = quantize_for_cpu(m)
            tag = "random-init (no ckpt)"

        step_t = torch.randn(1, 3, 3, IMG_SIZE, IMG_SIZE) if use_3d_stem else torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
        feats_t = torch.randn(1, 35, 512)
        with torch.no_grad():
            _ = m.encoder.encode_single_frame(step_t)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = m.encoder.encode_single_frame(step_t)
            cnn_ms = ((time.perf_counter() - t0) / 10) * 1000.0

            _ = m.decode_from_features(feats_t)
            t0 = time.perf_counter()
            for _ in range(25):
                _ = m.decode_from_features(feats_t)
            dec_ms = ((time.perf_counter() - t0) / 25) * 1000.0

        print(f"{backbone.upper()}+{arch.upper():<7} ({tag}) | CNN/step: {cnn_ms:.1f} ms | Decoder: {dec_ms:.2f} ms | Est. Stream FPS (stride=2): {2000.0/(cnn_ms+dec_ms):.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lip2Speech Real-Time CPU Webcam Client")
    parser.add_argument("--arch", choices=["gru", "bilstm", "fewshot"], default="gru")
    parser.add_argument("--backbone", choices=["resnet34", "resnet50"], default="resnet34")
    parser.add_argument("--no-3d-stem", action="store_true", help="Disable 3D-Conv stem (use 2D stem)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument("--video", type=str, default=None, help="Optional local video file instead of webcam")
    parser.add_argument("--window", type=int, default=35, help="Sliding feature window length (frames)")
    parser.add_argument("--stride", type=int, default=2, help="Run CNN every Nth frame for smooth CPU FPS")
    parser.add_argument("--quantize", action="store_true", help="Enable INT8 dynamic quantization on CPU")
    parser.add_argument("--benchmark-cpu", action="store_true", help="Benchmark local CPU latency and exit")
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    use_3d_stem = not args.no_3d_stem

    if args.benchmark_cpu:
        run_cpu_benchmark(quantize=args.quantize, use_3d_stem=use_3d_stem)
        return

    arch = args.arch
    backbone = args.backbone
    model = load_local_model(arch, backbone=backbone, quantize=args.quantize, use_3d_stem=use_3d_stem)

    prototypes: Dict[str, torch.Tensor] = {}
    proto_path = CKPT_DIR / "fewshot_prototypes.pt"
    if proto_path.exists():
        prototypes = torch.load(proto_path, map_location="cpu")

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.video or f'camera {args.camera}'}")

    detector = MouthDetector()
    rgb_ring: deque[torch.Tensor] = deque(maxlen=3)
    feat_buffer: deque[torch.Tensor] = deque(maxlen=args.window)
    sentence_words: List[str] = []
    live_text = ""
    frame_idx = 0
    fps_ema = 0.0
    last_t = time.perf_counter()

    # Few-shot custom recording state
    recording_custom_label: Optional[str] = None
    custom_frames: List[torch.Tensor] = []

    print("\nControls: [SPACE]=Speak Sentence | [A]=Accept Live Words | [C]=Clear | [F]=Record Few-Shot Word | [Q]=Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        mouth_rgb, (mx, my, mw, mh) = detector.detect_and_crop(frame)

        if frame_idx % args.stride == 0:
            t_frame = VAL_TRANSFORM(mouth_rgb)
            rgb_ring.append(t_frame)
            if use_3d_stem:
                if len(rgb_ring) < 3:
                    step_input = t_frame.unsqueeze(0).unsqueeze(1).repeat(1, 3, 1, 1, 1)
                else:
                    step_input = torch.stack(list(rgb_ring), dim=0).unsqueeze(0)  # (1, 3, C, H, W)
            else:
                step_input = t_frame.unsqueeze(0)

            with torch.no_grad():
                feat = model.encoder.encode_single_frame(step_input).squeeze(0)  # (512,)
            feat_buffer.append(feat)

            if recording_custom_label is not None:
                custom_frames.append(feat)
                if len(custom_frames) >= 16:
                    clip_feats = torch.stack(custom_frames).unsqueeze(0)
                    with torch.no_grad():
                        emb = model.decoder.forward_embedding(clip_feats).squeeze(0)
                    prototypes[recording_custom_label] = F.normalize(emb, p=2, dim=-1)
                    print(f"[Few-Shot] Registered custom word prototype: '{recording_custom_label}'")
                    recording_custom_label = None
                    custom_frames.clear()

            if len(feat_buffer) >= 15 and frame_idx % (args.stride * 4) == 0:
                seq_feats = torch.stack(list(feat_buffer)).unsqueeze(0)  # (1, T, 512)
                with torch.no_grad():
                    if arch == "fewshot" and prototypes:
                        emb = model.decoder.forward_embedding(seq_feats[:, -16:, :]).squeeze(0)
                        best_word, best_sim = "", -1.0
                        for w, p in prototypes.items():
                            sim = float(torch.dot(emb, p))
                            if sim > best_sim:
                                best_sim, best_word = sim, w
                        live_text = f"{best_word} ({best_sim:.2f})" if best_sim > 0.35 else "..."
                    else:
                        logits = model.decode_from_features(seq_feats)
                        live_text = ctc_greedy_decode(logits, ix_to_word=IX_TO_WORD)[0]

        now = time.perf_counter()
        inst_fps = 1.0 / max(1e-4, now - last_t)
        fps_ema = 0.85 * fps_ema + 0.15 * inst_fps
        last_t = now

        # Draw HUD
        cv2.rectangle(frame, (mx, my), (mx + mw, my + mh), (0, 220, 100), 2)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 95), (20, 20, 20), -1)
        cv2.putText(frame, f"Model: {backbone.upper()}+{arch.upper()} | FPS: {fps_ema:.1f} | Buf: {len(feat_buffer)}/{args.window}",
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)
        cv2.putText(frame, f"Live: {live_text}",
                    (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(frame, f"Sentence: {' '.join(sentence_words)}",
                    (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1)

        cv2.imshow("Lip2Speech Real-Time (CPU)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("a") and live_text.strip():
            sentence_words.extend(live_text.split()[:3])
        elif key == ord("c"):
            sentence_words.clear()
            live_text = ""
        elif key == ord(" "):
            full_sentence = " ".join(sentence_words) if sentence_words else live_text
            print(f"[Speak] {full_sentence}")
            speak_async(full_sentence)
        elif key == ord("f") and arch == "fewshot":
            recording_custom_label = input("\nEnter custom word label to record (16 frames): ").strip()
            custom_frames.clear()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
