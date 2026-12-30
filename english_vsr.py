"""Open-vocabulary English video-only recognition, for non-commercial research."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import os
import time
import cv2
import numpy as np

from setup_english import MODELS, prepare

FPS, LIMIT = 25, 12


@dataclass
class Result:
    text: str
    seconds: float
    compute: float
    fps: float
    detection_rate: float
    strip: np.ndarray


def decode(ids, tokens):
    prev, pieces = -1, []
    for k in ids:
        if k != prev and k not in (0, len(tokens)-1):
            pieces.append(tokens[k])
        prev = k
    return "".join(pieces).replace("\u2581"," ").strip()


def timeline(times, duration):
    times = np.asarray(times, dtype=float)
    if len(times) < 2 or not 0.6 <= duration <= LIMIT + .001:
        raise ValueError(f"Use a single utterance lasting 0.6 to {LIMIT} seconds.")
    if (not np.isfinite(times).all() or np.min(np.diff(times)) < 0
            or np.max(np.diff(np.r_[0, times, duration])) > .35):
        raise ValueError("Video stalled. Close other camera apps and retry.")
    targets = np.arange(round(duration*FPS))/FPS
    right = np.searchsorted(times, targets).clip(0,len(times)-1)
    left = (right-1).clip(0)
    return np.where(abs(times[left]-targets)<=abs(times[right]-targets), left, right)


def compact(frame):
    h,w = frame.shape[:2]
    if max(h,w) <= 720:
        return frame
    k = 720 / max(h,w)
    return cv2.resize(frame, (round(w*k),round(h*k)), interpolation=cv2.INTER_AREA)


def video_samples(path):
    cap = cv2.VideoCapture(str(path))
    try:
        rate = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1 <= rate <= 240:
            raise ValueError("Cannot read the video or its frame rate.")
        samples, n = [], 0
        while cap.grab():
            if n >= round(LIMIT * rate):
                raise ValueError(f"Choose one clip at most {LIMIT} seconds long.")
            # Limit memory for high-frame-rate files. Timing uses the original FPS.
            if len(samples) <= n*50/rate:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("Unreadable video frame.")
                samples.append((n/rate, compact(frame)))
            n += 1
        return samples, n/rate
    finally:
        cap.release()


def align(frames, points, reference):
    # MediaPipe alignment geometry from mpc001/auto_avsr, preparation/detectors.
    good = np.array([i for i,p in enumerate(points) if p is not None])
    n = len(frames)
    if (len(good) < .70*n or np.max(np.diff(np.r_[-1,good,n])) > 10):
        raise ValueError("Face tracking was lost. Face the camera in even light and retry.")
    flat = np.array([points[i] for i in good]).reshape(len(good),8)
    pts = np.stack([np.interp(np.arange(n),good,c) for c in flat.T],axis=1).reshape(n,4,2)
    crops = []
    for i,bgr in enumerate(frames):
        r = min(i,n-i-1,6)
        stable = pts[i-r:i+r+1].mean(axis=0)
        stable += pts[i].mean(axis=0)-stable.mean(axis=0)
        transform,_ = cv2.estimateAffinePartial2D(stable,reference,method=cv2.LMEDS)
        if transform is None or not np.isfinite(transform).all():
            raise ValueError("Unstable face alignment. Move closer and retry.")
        center = transform[:,:2] @ stable[3] + transform[:,2]
        if max(abs(center-128))>53:
            raise ValueError("Mouth outside the expected region. Face the camera.")
        x,y = np.rint(center).astype(int)
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        warped = cv2.warpAffine(gray,transform,(256,256))
        crops.append(warped[y-44:y+44,x-44:x+44])
    return np.stack(crops), len(good)/n


class EnglishReader:
    def __init__(self, folder=MODELS):
        import onnxruntime as ort
        import mediapipe as mp
        self.mp = mp
        folder = prepare(Path(folder))
        self.tokens = json.loads((folder/"tokens.json").read_text(encoding="utf8"))
        if len(self.tokens)!=5049 or self.tokens[0]!="<blank>" or self.tokens[-1]!="<eos>":
            raise ValueError("English vocabulary does not match the model.")
        face = np.load(folder/"20words_mean_face.npy",allow_pickle=False)
        self.reference = np.stack([face[i:j].mean(axis=0) for i,j in ((36,42),(42,48),(31,36),(48,68))])
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = min(4,os.cpu_count() or 2)
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(folder/"lipread_ctc.int8.onnx"), opt,
                                            providers=["CPUExecutionProvider"])
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=(folder/"blaze_face_short_range.tflite").read_bytes()),
            min_detection_confidence=.5)
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def locate(self, bgr):
        h,w = bgr.shape[:2]
        im = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                           data=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        faces = self.detector.detect(im).detections
        if not faces:
            return None
        if len(faces)>1:
            raise ValueError("Multiple faces detected. Use a clip with a single speaker.")
        return np.array([(int(p.x*w),int(p.y*h)) for p in faces[0].keypoints[:4]])

    def transcribe(self, samples, duration):
        start = time.monotonic()
        idx = timeline([s[0] for s in samples],duration)
        frames = [samples[i][1] for i in idx]
        points = [self.locate(frame) for frame in frames]
        crops,rate = align(frames,points,self.reference)
        if not np.any(crops[1:] != crops[0]):
            raise ValueError("No motion. Check the recording.")
        data = (crops.astype(np.float32)/255.0 - .421) / .165
        lp = self.session.run(["log_probs"],{"video":data[None,None]})[0]
        if lp.shape != (len(frames),len(self.tokens)) or not np.isfinite(lp).all():
            raise ValueError(f"Unexpected model output {lp.shape}")
        text = decode(lp.argmax(axis=-1),self.tokens)
        strip = np.hstack(crops[np.linspace(0,len(frames)-1,6).round().astype(int)])
        return Result(text,duration,time.monotonic()-start,len(samples)/duration,rate,strip)

    def file(self,path):
        return self.transcribe(*video_samples(path))

    def close(self):
        self.detector.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    args=parser.parse_args()
    reader=EnglishReader()
    try:
        result=reader.file(args.video)
        print(result.text or "(no words detected)")
        print(f"{result.seconds:.2f}s clip | {result.compute:.2f}s processing | face in {result.detection_rate:.0%} of frames")
    finally:
        reader.close()
