"""CPU webcam for M8. Run python m8_live.py, then click Start camera."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
import torch

from grid_infer import FPS, FRAMES, HEIGHT, WIDTH, MouthCrop, read_video
from m8_live_model import Reader, find_bundle, save_atomic, ENROLL, PRACTICE, distance

ROOT = Path(__file__).resolve().parent
DURATION = FRAMES / FPS
INK, TEAL, BG, SUB = "#172e40", "#007467", "#eef3f5", "#476073"


def display_prediction(greedy, beam):
    """Flag unusually short decodes without using a prompt or altering raw scores."""
    count = len(greedy.split())
    if count < 4:
        return f"Retry · {count} greedy word{'s' if count != 1 else ''}", True
    return beam, False


def sample_clip(samples, start):
    """Map camera timestamps to the model clock, rejecting missing or stalled video."""
    if not samples:
        raise ValueError("No frames received. Check your camera.")
    times = np.array([t - start for t, _ in samples])
    if times[0] > .2 or times[-1] < DURATION-.2 or np.diff(times).max(initial=0) > .25 or len(times) < 36:
        raise ValueError("Camera too slow. Close other video apps and try again.")
    if any(c is None for _, c in samples):
        raise ValueError("Lost the face during capture. Recenter and retry.")
    targets = np.arange(FRAMES) / FPS
    right = np.searchsorted(times, targets).clip(0, len(times)-1)
    left = (right-1).clip(0)
    indices = np.where(np.abs(times[left]-targets) <= np.abs(times[right]-targets), left, right)
    frames = np.stack([samples[i][1] for i in indices])
    if np.array_equal(frames, np.broadcast_to(frames[0], frames.shape)):
        raise ValueError("Camera image is frozen. Please retry.")
    return frames


class Take:
    """Collect timestamped camera crops independently of the preview refresh rate."""
    def __init__(self):
        self.lock = threading.Lock()
        self.start = None
        self.samples = []

    def arm(self, start):
        with self.lock:
            self.samples.clear()
            self.start = start

    def push(self, stamp, roi):
        with self.lock:
            if self.start is not None and self.start <= stamp < self.start+DURATION:
                self.samples.append((stamp, roi))

    def finish(self):
        with self.lock:
            start, samples = self.start, self.samples
            self.start, self.samples = None, []
        return sample_clip(samples, start), len(samples)


def check_take(frames):
    """Catch obvious failed captures before grammar-constrained decoding."""
    middle = frames[:, 8:40, 16:80].astype(np.float32)
    level = float(np.median(middle))
    if level < 22 or level > 240:
        raise ValueError("Mouth crop too dark or washed out. Adjust your front light.")
    if np.percentile(middle, 95) - np.percentile(middle, 5) < 14:
        raise ValueError("Very little mouth detail. Move closer and check focus.")
    motion = np.abs(middle[4:] - middle[:-4]).mean(axis=(1, 2))
    if np.percentile(motion, 90) < 1.5:
        raise ValueError("Almost no movement in the mouth crop. Check the strip and retry.")


def camera_rate(stamps, now):
    """Estimate delivered frames per second over the last two seconds."""
    stamps.append(now)
    while stamps[0] < now - 2:
        stamps.popleft()
    elapsed = now - stamps[0]
    return (len(stamps) - 1) / elapsed if elapsed >= 1 else None


def capture_hint(crop, rate):
    # Advisory only. Illumination and skin tone both affect pixel intensity.
    center = crop[8:40, 16:80]
    if np.median(center) < 80 and np.ptp(np.percentile(center, [5, 95])) < 60:
        return "Try more light from the front"
    if rate is not None and rate < FPS - 1:
        return "Try brighter light or another camera"
    return "Keep both lip corners in frame"


class Camera:
    def __init__(self, index, box):
        self.index, self.box = index, box
        self.take = Take()
        self.manual = None
        self.rate = None
        self.stop = threading.Event()
        self.latest = self.error = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.index)
            if not cap.isOpened():
                raise RuntimeError("Camera unavailable. Check Windows camera access or try --camera 1.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            # The driver may ignore this request. Use observed timestamps for sampling.
            if not cap.set(cv2.CAP_PROP_FPS, 30):
                cap.set(cv2.CAP_PROP_FPS, FPS)
            stamps = deque()
            tracker = MouthCrop(self.box)
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Could not read the webcam. Close other camera apps.")
                stamp = time.monotonic()
                self.rate = camera_rate(stamps, stamp)
                fixed = self.manual or self.box
                if tracker.fixed != fixed:
                    tracker = MouthCrop(fixed)
                roi = tracker(frame)
                if tracker.fixed is None and tracker.last_detection is not None and tracker.index-tracker.last_detection > 24:
                    tracker.box = roi = None
                self.take.push(stamp, roi)
                if roi is not None:
                    x, y, w, h = np.rint(tracker.box).astype(int)
                    color = (160, 245, 80)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    # These alignment marks are drawn only after extracting the model input.
                    for edge, direction in ((x, -1), (x+w, 1)):
                        cv2.line(frame, (edge, y+h//2), (edge+direction*7, y+h//2), color, 2)
                    for edge, direction in ((y, -1), (y+h, 1)):
                        cv2.line(frame, (x+w//2, edge), (x+w//2, edge+direction*7), color, 2)
                # Mirror the display only. The network receives unmirrored grayscale crops.
                self.latest = (stamp, frame, roi, None if roi is None else tuple(tracker.box))
        except Exception as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()


class Profile:
    """Only explicit enrollment saves data. Neither raw video nor audio is written."""
    def __init__(self, folder, reader):
        self.folder = folder / reader.sha[:16]
        self.examples = []
        self.reader = reader
        self.adapter = self.saved = None
        for i, phrase in enumerate(ENROLL):
            path = self.folder / f"support_{i:03d}.pt"
            if not path.exists():
                break
            item = torch.load(path, map_location="cpu", weights_only=True)
            x = item["features"]
            if (item["weights_sha256"] != reader.sha or item["phrase"] != phrase or
                    tuple(x.shape) != (1,FRAMES,512) or not torch.isfinite(x).all()):
                raise ValueError("Incompatible enrollment data. Use a new --profile name.")
            self.examples.append(x)
        if (self.folder/"personal.pt").is_file():
            self.activate(torch.load(self.folder/"personal.pt", map_location="cpu", weights_only=True))

    def add(self, features):
        i = len(self.examples)
        item = dict(features=features, phrase=ENROLL[i], weights_sha256=self.reader.sha)
        save_atomic(self.folder / f"support_{i:03d}.pt", item)
        self.examples.append(features)

    def activate(self, saved):
        adapter = self.reader.restore(saved)
        self.adapter, self.saved = adapter, saved

    def train(self, progress):
        n = max(k for k in self.reader.recipes if k <= len(self.examples))
        saved = self.reader.fit(self.examples[:n], progress)
        save_atomic(self.folder/"personal.pt", saved)
        self.activate(saved)


class Window:
    def __init__(self, root, reader, profile, args):
        self.root, self.reader, self.profile, self.args = root, reader, profile, args
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.camera = self.start = self.future = self.pending = None
        self.latest = self.roi = None
        self.preview_geom = None
        self.task = self.progress = ""
        self.index = 0
        self.scores = []
        root.title("Lip2Speech   /   GRID webcam   /   Capture review")
        root.configure(bg=BG)
        root.minsize(930, 680)
        root.geometry("1040x715")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<space>", self.space)
        root.bind("<Escape>", lambda e: self.cancel())
        self.status = tk.StringVar(value="Click Start camera. No microphone is used.")
        self.mode = tk.StringVar(value="Practice")
        self.personal = tk.BooleanVar(value=profile.adapter is not None)
        self.two_views = tk.BooleanVar(value=False)
        self.auto = tk.BooleanVar()
        self.phrase, self.tip, self.name = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.grid, self.greedy, self.stats = tk.StringVar(value="—"), tk.StringVar(value="—"), tk.StringVar()
        self.faces = tk.StringVar(value="Camera off")
        def label(parent, text, size=11, color=INK, bold=False, **opts):
            arg = {"textvariable":text} if isinstance(text, tk.Variable) else {"text":text}
            return tk.Label(parent, bg=parent["bg"], fg=color, justify="left", anchor="w",
                            font=("Segoe UI",size,"bold" if bold else "normal"), **arg, **opts)
        def button(parent, text, fn, primary=False):
            return tk.Button(parent, text=text, command=fn, font=("Segoe UI",10,"bold"),
                             bg=TEAL if primary else "#dce7ec", fg="white" if primary else INK,
                             relief="flat", padx=12, pady=7, cursor="hand2", takefocus=0)
        header = tk.Frame(root, bg=INK, padx=20, pady=11)
        header.pack(fill="x")
        label(header,"Lip2Speech   /   GRID",16,"white",True).pack(side="left")
        label(header,self.name,11,"#a9efe4").pack(side="right")
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=16,pady=12)
        left = tk.Frame(body,bg=BG)
        left.place(relx=0,rely=0,relwidth=.57,relheight=1)
        right = tk.Frame(body,bg="white",padx=16,pady=10)
        right.place(relx=.585,rely=0,relwidth=.415,relheight=1)
        self.cam_btn = button(left,"Start camera",self.toggle_camera)
        self.cam_btn.pack(side="bottom",fill="x",pady=3)
        self.review = tk.Label(left,bg="#142536",text="Your last take will appear here",fg="white",
                               font=("Segoe UI",10),pady=2)
        self.review.pack(side="bottom",fill="x")
        self.quality = tk.StringVar(value="Click your lips to fix the crop. Right-click to resume tracking.")
        label(left,self.quality,10,SUB).pack(side="bottom",fill="x",pady=2)
        label(left,self.faces,10,SUB).pack(side="bottom",fill="x",pady=4)
        self.view = tk.Label(left,bg="#142536",text="Camera off",fg="white",font=("Segoe UI",15))
        self.view.pack(fill="both",expand=True)
        self.view.bind("<Button-1>", self.center_crop)
        self.view.bind("<Button-3>", self.track_face)
        self.view.bind("<MouseWheel>", self.resize_crop)
        tabs = tk.Frame(right,bg="white")
        tabs.pack(fill="x",pady=3)
        self.tabs = []
        for name in ("Practice","Free","Enroll"):
            tab = tk.Radiobutton(tabs,text=name,variable=self.mode,value=name,indicatoron=False,
                command=self.change_mode,selectcolor="#cdeee6",bg=BG,fg=INK,font=("Segoe UI",10,"bold"),
                relief="flat",pady=6, takefocus=0)
            tab.pack(side="left",expand=True,fill="x",padx=2)
            self.tabs.append(tab)
        label(right,self.phrase,15,INK,True,wraplength=330,height=2).pack(fill="x",pady=2)
        label(right,self.tip,10,SUB,wraplength=330,height=3).pack(fill="x")
        self.bar = ttk.Progressbar(right,maximum=100)
        self.bar.pack(fill="x",pady=5)
        actions = tk.Frame(right,bg="white")
        actions.pack(fill="x",pady=3)
        self.record_btn = button(actions,"Record   [Space]",self.record,True)
        self.record_btn.pack(side="left",expand=True,fill="x")
        self.next_btn = button(actions,"Next prompt",self.next)
        self.next_btn.pack(side="right",padx=(6,0))
        options = tk.Frame(right,bg="white")
        options.pack(fill="x")
        self.repeat_btn = tk.Checkbutton(options,text="Repeat",bg="white",fg=SUB,
                                         variable=self.auto,takefocus=0,anchor="w")
        self.repeat_btn.pack(side="left")
        self.flip_btn = tk.Checkbutton(options,text="Also check mirrored view",bg="white",fg=SUB,
                                       variable=self.two_views,command=self.reset_scores,takefocus=0)
        self.flip_btn.pack(side="right")
        label(right,"GRID BEAM   /   RESULT",9,TEAL,True).pack(fill="x",pady=(8,0))
        label(right,self.grid,14,INK,True,wraplength=330,height=2).pack(fill="x")
        label(right,"GREEDY   /   NO GRAMMAR",9,TEAL,True).pack(fill="x")
        label(right,self.greedy,11,INK,wraplength=330,height=2).pack(fill="x")
        label(right,self.stats,10,SUB,wraplength=325,height=2).pack(fill="x")
        self.use = tk.Checkbutton(right, text="Use my personal adapter",variable=self.personal,
                                  command=self.reset_scores,bg="white",fg=TEAL,anchor="w",takefocus=0)
        self.use.pack(fill="x")
        self.train_btn = button(right,"Fit personal adapter",self.train)
        self.train_btn.pack(fill="x",pady=3)
        label(root,self.status,11,INK,True,wraplength=870,height=2).pack(fill="x",padx=18,pady=(0,6))
        self.change_mode()
        self.tick()

    def space(self, event):
        self.record()
        return "break"

    def reset_scores(self):
        self.scores.clear()
        self.stats.set("")
        self.grid.set("—")
        self.greedy.set("—")
        self.controls()

    def change_mode(self):
        self.auto.set(False)
        self.pending = None
        self.grid.set("—")
        self.greedy.set("—")
        self.stats.set("")
        self.controls()

    def controls(self):
        mode = self.mode.get()
        n = len(self.profile.examples)
        busy = self.future is not None or self.start is not None
        waiting = self.pending is not None
        use = self.personal.get() and self.profile.adapter is not None
        self.name.set("CPU   /   "+(f"{self.profile.saved['settings']['variant']}   /   {self.profile.saved['shots']} clips" if use else "Zero-shot   /   no enrollment"))
        for tab in self.tabs:
            tab.config(state="disabled" if busy or waiting else "normal")
        self.use.config(state="disabled" if busy or waiting or not self.profile.adapter or mode=="Enroll" else "normal")
        self.repeat_btn.config(state="disabled" if mode=="Enroll" or waiting else "normal")
        self.flip_btn.config(state="disabled" if mode=="Enroll" or busy or waiting else "normal")
        self.cam_btn.config(text="Stop camera" if self.camera else "Start camera")
        self.record_btn.config(text="Save example" if waiting else "Record   [Space]",
                               state="disabled" if busy or (mode=="Enroll" and n>=len(ENROLL)) else "normal")
        self.next_btn.config(text="Discard" if waiting else "Next prompt",
                             state="normal" if waiting or (mode=="Practice" and not busy) else "disabled")
        fit_at = max((k for k in self.reader.recipes if k <= n),default=0)
        self.train_btn.config(text=f"Fit using {fit_at} clips   /   {n} saved" if n else "Enroll clips to fit your adapter",
                              state="normal" if fit_at and not busy and not waiting else "disabled")
        if mode=="Practice":
            self.phrase.set(PRACTICE[self.index])
            letter = PRACTICE[self.index].split()[3]
            hint = 'Say A as “ay”.' if letter == "a" else f"Say the letter {letter.upper()} by name."
            self.tip.set(f"Wait for Speak now. Say all six words in three seconds. {hint}")
        elif mode=="Free":
            self.phrase.set("Choose a GRID sentence")
            self.tip.set("Command + color + preposition + letter + digit + adverb. Example: lay red by f three soon.")
        else:
            self.phrase.set(ENROLL[n] if n<len(ENROLL) else "100 examples saved")
            next_fit = next((k for k in sorted(self.reader.recipes) if k>n and k>=5),100)
            self.tip.set(f"Save {next_fit-n} more for the {next_fit}-clip fit. Say all six words. Features and labels stay on this computer.")

    def set_box(self, cx, cy, width, w, h):
        width = min(max(64,width),w,2*h)
        height = width/2
        x = min(max(0,cx-width/2),w-width)
        y = min(max(0,cy-height/2),h-height)
        self.camera.manual = (x/w,y/h,width/w,height/h)
        self.status.set("Crop fixed. Stay still, use the wheel to resize, or right-click to reset.")

    def center_crop(self, event):
        if not self.camera or self.start is not None or not self.preview_geom:
            return
        dw,dh,w,h,box = self.preview_geom
        x = event.x-(self.view.winfo_width()-dw)/2
        y = event.y-(self.view.winfo_height()-dh)/2
        if 0 <= x < dw and 0 <= y < dh:
            self.set_box((1-x/dw)*w, y*h/dh, box[2] if box else w*.25,w,h)

    def resize_crop(self, event):
        if self.camera and self.camera.manual and self.start is None and self.preview_geom:
            _,_,w,h,_ = self.preview_geom
            x,y,a,b = self.camera.manual
            self.set_box((x+a/2)*w,(y+b/2)*h,a*w*(1.08 if event.delta>0 else 1/1.08),w,h)

    def track_face(self, event):
        if self.camera and self.start is None:
            self.camera.manual = None
            self.status.set("Original crop settings restored.")

    def next(self):
        if self.pending is not None:
            self.pending = None
            self.status.set("Take discarded. Record the same prompt again.")
        else:
            self.index = (self.index+1) % len(PRACTICE)
        self.grid.set("—")
        self.greedy.set("—")
        self.controls()

    def toggle_camera(self):
        self.cancel()
        self.latest = self.roi = None
        self.preview_geom = None
        self.review.config(image="",text="Your last take will appear here")
        self.review.image = None
        self.quality.set("Click your lips to fix the crop. Right-click to resume tracking.")
        if self.camera:
            self.camera.stop.set()
            self.camera = None
            self.view.config(image="",text="Camera off")
            self.view.image = None
            self.faces.set("Camera off")
            self.status.set("Camera stopped.")
        else:
            self.camera = Camera(self.args.camera,self.args.box)
            self.status.set("Opening camera…")
        self.controls()

    def cancel(self):
        self.start = None
        self.auto.set(False)
        if self.camera:
            self.camera.take.arm(None)
        self.bar["value"] = 0
        self.status.set("Capture stopped.")
        self.controls()

    def record(self):
        if self.future is not None or self.start is not None:
            return
        if self.pending is not None:
            try:
                self.profile.add(self.pending)
            except OSError as exc:
                self.status.set(str(exc))
                return
            self.pending = None
            self.controls()
            self.status.set("Saved locally. Continue reading or fit at the indicated label budget.")
            return
        if self.mode.get()=="Enroll" and len(self.profile.examples)>=len(ENROLL):
            return
        if not self.camera or self.roi is None or time.monotonic()-self.latest > .5:
            self.status.set("Start the camera and center your face until the mouth preview appears.")
            return
        self.start = time.monotonic()+1.5
        self.camera.take.arm(self.start)
        self.bar["value"] = 0
        self.grid.set("—")
        self.greedy.set("—")
        self.controls()

    def train(self):
        self.auto.set(False)
        self.task = "Fit"
        self.progress = "Fitting on CPU…"
        def update(step, total):
            self.progress = f"Fitting your adapter on CPU   /   step {step} of {total}"
        self.future = self.pool.submit(self.profile.train,update)
        self.controls()

    def process(self, frames, mode, adapter, two_views):
        t0 = time.monotonic()
        x = self.reader.encode(frames)
        if mode=="Enroll":
            return x
        if two_views:
            x = torch.cat((x, self.reader.encode(frames[:,:,::-1].copy())))
        greedy, beam = self.reader.predict(x,adapter)
        baseline = None
        if adapter is not None and mode=="Practice":
            _, baseline = self.reader.predict(x)
        return greedy, beam, baseline, time.monotonic()-t0

    def finish(self):
        done, self.future = self.future, None
        result = done.result()
        self.bar["value"] = 0
        if self.task=="Fit":
            self.personal.set(True)
            self.mode.set("Practice")
            self.reset_scores()
            self.status.set("Personal adapter saved. Test it with new practice phrases.")
        elif self.task=="Enroll":
            self.pending = result
            self.status.set("Did you read the prompt correctly? Space saves its features locally. Discard retries.")
        else:
            greedy, beam, baseline, seconds = result
            message, retry = display_prediction(greedy, beam)
            self.grid.set(message)
            self.greedy.set(greedy or "(blank)")
            if self.task=="Practice":
                target = PRACTICE[self.index]
                # Always score the raw beam, even when the display asks for a retry.
                edits = distance(target.split(),beam.split())
                base_edits = distance(target.split(),baseline.split()) if baseline is not None else None
                self.scores.append((edits, beam==target, base_edits))
                n = len(self.scores)
                wer = 100*sum(row[0] for row in self.scores)/(6*n)
                report = f"Raw beam · {edits} edits · Exact {sum(row[1] for row in self.scores)}/{n}"
                if baseline is None:
                    report += f"\nWER {wer:.1f}%"
                else:
                    original = 100*sum(row[2] for row in self.scores)/(6*n)
                    report += f"\nWER   Base {original:.1f}%  /  Personal {wer:.1f}%"
                self.stats.set(report)
            if retry:
                self.auto.set(False)
                self.status.set("Too few words for a six-word guess. Check the mouth snapshots, then press Space to retry.")
            elif self.task=="Practice" and baseline is None and edits:
                self.status.set("Zero-shot missed words. Try Enroll with five saved examples, then Fit.")
            else:
                self.status.set(f"Prediction in {seconds:.2f} s. Press Space for another take or Esc to stop.")
            if self.auto.get() and self.camera:
                self.root.after(1700,self.repeat)
        self.controls()

    def repeat(self):
        if self.auto.get() and self.camera and not self.future and self.start is None:
            if self.mode.get()=="Practice":
                self.next()
            self.record()

    def show(self, stamp, frame, crop, box):
        self.latest, self.roi = stamp, crop
        w,h = max(2,self.view.winfo_width()),max(2,self.view.winfo_height())
        img = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        img.thumbnail((w,h),Image.Resampling.BILINEAR)
        self.preview_geom = (*img.size,frame.shape[1],frame.shape[0],box)
        if crop is not None:
            thumb = Image.fromarray(crop).resize((144,72))
            img.paste(thumb,(10,10))
            rate = self.camera.rate
            live = f"Live {rate:.1f} fps  /  " if rate is not None else ""
            self.faces.set(live + ("Wheel to resize · Right-click to reset" if self.camera.manual
                                   else "Click the middle of your lips to center the box"))
            if self.review.image is None:
                self.quality.set(f"Target {FPS} fps  /  " + capture_hint(crop, rate))
        else:
            self.faces.set("No face detected   /   Face the camera in bright, even light")
        pic = ImageTk.PhotoImage(img)
        self.view.config(image=pic,text="")
        self.view.image = pic

    def review_take(self, frames, count):
        strip = np.hstack(frames[[3, 16, 30, 44, 58, 71]])
        photo = ImageTk.PhotoImage(Image.fromarray(strip).resize((474,40)))
        self.review.config(image=photo,text="")
        self.review.image = photo
        rate = count/DURATION
        self.quality.set(f"Last take {rate:.1f} fps  /  " + capture_hint(frames[FRAMES//2], rate))
        check_take(frames)

    def tick(self):
        try:
            if self.camera:
                if self.camera.error:
                    error = self.camera.error
                    self.toggle_camera()
                    raise RuntimeError(error)
                latest = self.camera.latest
                if latest and latest[0] != self.latest:
                    if self.latest is None:
                        self.status.set("Camera open. Press Space when ready. Esc cancels a take.")
                    self.show(*latest)
            if self.start is not None:
                elapsed = time.monotonic()-self.start
                if elapsed<0:
                    self.status.set(f"Get ready…   {abs(elapsed):.1f} s")
                    self.tip.set(self.status.get())
                elif elapsed<DURATION:
                    self.status.set(f"Speak now   /   {DURATION-elapsed:.1f} s left")
                    self.tip.set(self.status.get())
                    self.bar["value"] = elapsed*100/DURATION
                elif elapsed >= DURATION+.06:
                    self.start = None
                    frames, count = self.camera.take.finish()
                    self.review_take(frames,count)
                    self.bar["value"] = 100
                    self.task = self.mode.get()
                    adapter = self.profile.adapter if self.personal.get() else None
                    self.future = self.pool.submit(self.process,frames,self.task,adapter,self.two_views.get())
                    self.progress = "Processing on CPU…"
                    self.controls()
            if self.future is not None:
                if self.future.done():
                    self.finish()
                else:
                    self.status.set(self.progress)
        except Exception as exc:
            self.cancel()
            self.status.set(f"Please retry. {exc}")
            print(type(exc).__name__,exc,flush=True)
        self.root.after(12,self.tick)

    def close(self):
        if self.camera:
            self.camera.stop.set()
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,help="M8 validation or generalization ZIP")
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--threads",type=int,default=min(4,os.cpu_count() or 2))
    parser.add_argument("--profile",default="me",help="Separate enrollment name per person")
    parser.add_argument("--box",nargs=4,type=float,help="Manual normalized x y width height")
    parser.add_argument("--video",type=Path,help="Test a single three-second clip instead of the webcam")
    parser.add_argument("--check",action="store_true",help="Verify model loading without a camera")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}",args.profile):
        parser.error("Use letters, numbers, hyphens and underscores for profile names.")
    if args.box:
        x,y,w,h = args.box
        if not (0 <= x < x+w <= 1 and 0 <= y < y+h <= 1):
            parser.error("Box must be inside the frame.")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    reader = Reader(args.bundle or find_bundle(ROOT))
    profile = Profile(ROOT/".m8_profiles"/args.profile,reader)
    print(f"Loaded M8 base, epoch {reader.epoch} | {len(profile.examples)} personal examples",flush=True)
    if args.check:
        features = reader.encode(np.full((FRAMES,HEIGHT,WIDTH),115,dtype=np.uint8))
        reader.predict(features, profile.adapter)
        print("CPU prediction check passed. Camera stayed off.")
        return
    if args.video:
        frames = read_video(args.video,args.box)
        if abs(len(frames)-FRAMES)>3:
            parser.error("Provide a single three-second clip.")
        frames = frames[np.linspace(0,len(frames)-1,FRAMES).round().astype(int)]
        greedy,beam = reader.predict(reader.encode(frames),profile.adapter)
        print("Greedy",greedy or "(blank)")
        print("GRID beam",display_prediction(greedy,beam)[0])
        return
    root = tk.Tk()
    Window(root, reader, profile, args)
    root.mainloop()


if __name__ == "__main__":
    main()
