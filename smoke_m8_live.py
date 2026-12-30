"""Offline checks with the saved M8 Kaggle ZIP. No camera access."""
import io
import json
import shutil
from pathlib import Path
import uuid
from concurrent.futures import Future
from collections import deque
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from heapq import nlargest
from threading import local

from grid_infer import normalize
from m8_live_model import Adapter, Reader, ENROLL, PRACTICE, VARIANTS, find_bundle
from m8_live import (sample_clip, check_take, Take, Profile, ROOT, Window, display_prediction,
                     camera_rate, capture_hint)


def check_retry():
    beam = "lay green in c five now"
    assert PRACTICE[0] == "bin blue at a two now"
    for greedy in ("", "c", "lay green in"):
        message, retry = display_prediction(greedy, beam)
        assert retry and beam not in message
    for greedy in ("lay green in c", beam):
        assert display_prediction(greedy, beam) == (beam, False)

    # Replay the reported result without a camera or a graphical display.
    values = {}
    def field(key):
        return SimpleNamespace(set=lambda x: values.update({key: x}), get=lambda: values[key])
    for baseline in (None, PRACTICE[0]):
        window = SimpleNamespace(future=Future(), task="Practice", bar={}, scores=[], index=0,
                                 controls=lambda: None, **{k: field(k) for k in
                                 ("grid", "greedy", "stats", "status", "auto")})
        window.auto.set(True)
        window.future.set_result(("c", beam, baseline, .2))
        Window.finish(window)
        assert values["grid"].startswith("Retry") and values["greedy"] == "c"
        assert not values["auto"] and "83.3%" in values["stats"]
        assert window.scores == [(5, False, 0 if baseline else None)]


def check():
    check_retry()
    torch.set_num_threads(2)
    path = find_bundle(ROOT)
    reader = Reader(path)
    assert not set(ENROLL) & set(PRACTICE)
    rng = np.random.default_rng(42)
    samples = [(10+i/30, rng.integers(0,256,(48,96),dtype=np.uint8)) for i in range(90)]
    frames = sample_clip(samples, 10.)
    assert frames.shape == (75,48,96)
    stamps = deque()
    assert camera_rate(stamps, 0.) is None
    for rate in (15, 25, 30):
        stamps.clear()
        for i in range(3*rate):
            observed = camera_rate(stamps, i/rate)
        assert abs(observed-rate) < .01
        assert ("another camera" in capture_hint(frames[0], observed)) == (rate == 15)
    assert "front" in capture_hint(frames[0]//6 + 40, 15.)
    slow = sample_clip(samples[::2], 10.)
    assert slow.shape == frames.shape and len(np.unique(slow, axis=0)) == 45
    print("15, 25 and 30 fps timing, capture hints and 45-to-75 frame sampling passed")
    capture = Take()
    capture.arm(10.)
    for t, image in [(9., None)] + samples + [(13.,None)]:
        capture.push(t, image)
    recorded, count = capture.finish()
    assert count == 90 and np.array_equal(recorded, frames)
    check_take(recorded)
    for empty in (np.zeros_like(frames), np.full_like(frames,120), frames[[0]*75]):
        try:
            check_take(empty)
        except ValueError:
            pass
        else:
            raise AssertionError("Failed capture was accepted")
    for invalid in (samples[:45], samples[::4], samples[:10]+[(10.34,None)]+samples[11:]):
        try:
            sample_clip(invalid, 10.)
        except ValueError:
            pass
        else:
            raise AssertionError("Undersampled or missing frames should be rejected.")
    cells = json.loads((ROOT/"m8_spatiotemporal_kaggle.ipynb").read_text(encoding="utf8"))["cells"]
    ctx = dict(torch=torch, nn=nn, F=F, models=models, nlargest=nlargest, local=local,
               np=np, DEVICE=torch.device("cpu"), SEED=42, RANK=16, TEMPORAL_WIDTH=16,
               RESIDUAL_SCALE=.25, VARIANTS=VARIANTS, DROPOUT=.35, BEAM_WIDTH=8)
    exec("".join(cells[3]["source"]), ctx)
    exec("SLOT_IDS ="+"".join(cells[9]["source"]).split("SLOT_IDS =")[1].split("def predict(")[0], ctx)
    base = ctx["GridNet"]().eval()
    base.load_state_dict(reader.base.state_dict())
    ctx["lower"], ctx["upper"] = [ctx["split_layer"](base.rnn, i) for i in (0,1)]
    x = reader.encode(frames)
    flip = reader.encode(frames[:,:,::-1].copy())
    assert reader.predict(torch.cat((x,flip))) == reader.predict(torch.cat((flip,x)))
    with torch.no_grad(), ZipFile(path) as z:
        ref = base.visual(F.pad(normalize(torch.from_numpy(frames))[None], (0,0,0,0,2,0)))
        torch.testing.assert_close(x, ref)
        logits = reader.logits(x)
        torch.testing.assert_close(logits, base(normalize(torch.from_numpy(frames))[None]))
        for variant in VARIANTS:
            torch.testing.assert_close(reader.logits(x,Adapter(variant)), logits)
        seen = set()
        for name in z.namelist():
            if not name.endswith("_r1.pt"):
                continue
            saved = torch.load(io.BytesIO(z.read(name)), map_location="cpu", weights_only=True)
            v = saved["settings"]["variant"]
            if v in seen:
                continue
            seen.add(v)
            adapter = reader.restore(saved)
            original = ctx["Adapter"](v).eval()
            original.load_state_dict(saved["adapter"])
            expected = ctx["readout"](base, original, ref)
            torch.testing.assert_close(reader.logits(x,adapter),expected)
            greedy, beam = reader.predict(x,adapter)
            assert greedy == ctx["decode"](expected[0].argmax(-1).tolist())
            assert beam == ctx["beam_decode"](expected[0].log_softmax(-1),grid=True)
        assert "M8-D" in seen
        print("Notebook parity passed for", sorted(seen))
    folder = Path.cwd()/("live_smoke_"+uuid.uuid4().hex)
    try:
        profile = Profile(folder, reader)
        profile.add(x)
        profile.train(None)
        other = Profile(folder, reader)
        assert other.saved["shots"] == len(other.examples) == 1
        assert reader.predict(x,other.adapter) == reader.predict(x,profile.adapter)
        print("Frame sampling, fitting and profile reload passed")
    finally:
        if folder.exists() and folder.resolve().parent == Path.cwd() and folder.name.startswith("live_smoke_"):
            shutil.rmtree(folder)


if __name__ == "__main__":
    check()
