"""Local CPU runtime for the trained M8 GRID notebook. No webcam or audio access here."""
from __future__ import annotations

import hashlib
from heapq import nlargest
import io
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from grid_infer import FPS, FRAMES, HEIGHT, WIDTH, SLOTS, VOCAB, WORD_ID, GridNet, normalize, decode

RANK = TEMPORAL_WIDTH = 16
RESIDUAL_SCALE = .25
SEED = 42
BEAM_WIDTH = 8
VARIANTS = ("M7", "M8-A", "M8-B", "M8-C", "M8-D")
DEVICE = torch.device("cpu")


def find_bundle(folder):
    folder = Path(folder)
    for pattern in ("m8_val_f03e4563ebce.zip", "m8_generalization_d74b5823c76c.zip",
                    "m8_val_*.zip", "m8_generalization_*.zip"):
        for path in sorted(folder.glob(pattern)):
            if path.is_file():
                return path
    raise FileNotFoundError("Place the Kaggle m8_val_...zip next to m8_live.py or specify --bundle PATH.")


def prompts():
    """Separate balanced enrollment and practice phrases. No answers go to the decoder."""
    rng = random.Random(847)
    result = ["bin blue at a two now", "set red by k five please", "place green with t eight soon"]
    while len(result) < 203:
        columns = []
        for slot in SLOTS:
            col = (slot * (100 // len(slot) + 1))[:100]
            rng.shuffle(col)
            columns.append(col)
        for row in zip(*columns):
            text = " ".join(row)
            if text not in result:
                result.append(text)
    return result[3:103], result[:3] + result[103:203]


ENROLL, PRACTICE = prompts()


class SpeakerAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(256))
        self.beta = nn.Parameter(torch.zeros(256))

    def forward(self, features):
        return self.gamma * features + self.beta

    def penalty(self):
        return (self.gamma - 1).square().mean() + self.beta.square().mean()


def split_layer(rnn, layer):
    block = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
    params = {k: rnn.state_dict()[k.replace("_l0", f"_l{layer}")] for k in block.state_dict()}
    block.load_state_dict(params, strict=True)
    return block.to(DEVICE).eval().requires_grad_(False)


class Adapter(nn.Module):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.film = SpeakerAdapter() if variant != "M8-B" else None
        self.middle = SpeakerAdapter() if variant == "M8-A" else None
        self.visual = self.temporal = None
        # Shared branches start identically across variants, independent of trial order.
        with torch.random.fork_rng(devices=[]):
            if variant in ("M8-B", "M8-D"):
                torch.random.default_generator.manual_seed(SEED + 17)
                self.visual = nn.Sequential(nn.Linear(512, RANK, bias=False),
                                            nn.Linear(RANK, 256, bias=False))
                nn.init.zeros_(self.visual[-1].weight)
            if variant in ("M8-C", "M8-D"):
                torch.random.default_generator.manual_seed(SEED + 19)
                self.temporal = nn.Sequential(nn.Conv1d(256, TEMPORAL_WIDTH, 1, bias=False),
                                              nn.Conv1d(TEMPORAL_WIDTH, TEMPORAL_WIDTH, 3, padding=1, groups=TEMPORAL_WIDTH, bias=False),
                                              nn.GELU(), nn.Conv1d(TEMPORAL_WIDTH, 256, 1, bias=False))
                nn.init.zeros_(self.temporal[-1].weight)

    def penalty(self):
        reg = 0.
        for layer in (self.film, self.middle):
            if layer is not None:
                reg = reg + layer.penalty()
        for branch in (self.visual, self.temporal):
            if branch is not None:
                reg = reg + branch[-1].weight.square().mean()
        return reg



def distance(a, b):
    line = list(range(len(b)+1))
    for i, left in enumerate(a, 1):
        prev, line = line, [i]
        for j, right in enumerate(b, 1):
            line.append(min(prev[j]+1, line[-1]+1, prev[j-1]+(left != right)))
    return line[-1]


SLOT_IDS = [tuple(WORD_ID[w] for w in slot) for slot in SLOTS]

def beam_decode(logp, grid=False, width=BEAM_WIDTH):
    """One [T, C] log-probability matrix, using probability rescaling at every step."""
    probs = logp.detach().cpu().double().clamp_min(-700).exp()
    if grid and len(probs) < len(SLOTS):
        raise ValueError("GRID decoding requires at least six frames")
    if not grid:
        shortlist = (probs[:, 1:].topk(min(width, len(VOCAB)-1), dim=1).indices+1).tolist()
    beam = {(): (1., 0.)}
    for t, p in enumerate(probs.tolist()):
        nxt = {}
        remaining = len(probs) - t - 1
        for prefix, (pb, pn) in beam.items():
            total = pb + pn
            last = prefix[-1] if prefix else 0
            if not grid or len(prefix) + remaining >= len(SLOTS):
                same = nxt.setdefault(prefix, [0., 0.])
                same[0] += total*p[0]
                if last:
                    same[1] += pn*p[last]
            if grid and len(prefix) == len(SLOTS):
                continue
            candidates = SLOT_IDS[len(prefix)] if grid else shortlist[t]
            for k in candidates:
                # A repeated word extends the prefix only after a blank.
                mass = (pb if k == last else total)*p[k]
                if mass:
                    nxt.setdefault(prefix+(k,), [0., 0.])[1] += mass
        kept = nlargest(width, nxt, key=lambda s: sum(nxt[s]))
        scale = sum(nxt[kept[0]])
        beam = {s: (nxt[s][0]/scale, nxt[s][1]/scale) for s in kept}
    best = max(beam, key=lambda s: sum(beam[s]))
    return " ".join(VOCAB[i] for i in best)


def visual(base, frames):
    x = normalize(torch.from_numpy(frames)).unsqueeze(0)
    padded = F.pad(x, (0, 0, 0, 0, 2, 0))
    z = base.stem(padded.unsqueeze(1)).transpose(1, 2)
    return base.body(z.flatten(0, 1)).reshape(1, len(frames), 512)


def save_atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


class Reader:
    def __init__(self, bundle):
        with ZipFile(bundle) as z:
            names = [n for n in z.namelist() if n.endswith("base/m1_bilstm_best.pt")]
            if len(names) != 1:
                raise ValueError("Choose the complete M8 validation or generalization ZIP.")
            prefix = names[0][:-len("base/m1_bilstm_best.pt")]
            lock = next((prefix+n for n in ("selection.json", "validation_lock.json")
                         if prefix+n in z.namelist()), None)
            if lock is None:
                raise ValueError("The M8 validation settings are missing from this ZIP.")
            settings = json.loads(z.read(lock))
            raw = z.read(names[0])
        self.sha = hashlib.sha256(raw).hexdigest()
        protocol = settings["protocol"]
        if protocol["weights_sha256"] != self.sha:
            raise ValueError("Checkpoint hash differs from the validation settings.")
        if (protocol["version"] != "M8-1" or protocol["quick"] or
                [protocol[k] for k in ("rank","width","scale","seed","beam_width")] !=
                [RANK, TEMPORAL_WIDTH, RESIDUAL_SCALE, SEED, BEAM_WIDTH]):
            raise ValueError("This app expects the full M8-1 experiment settings.")
        self.recipes = {int(k): v for k, v in settings["choices"].items()}
        self.hp = protocol["baseline"]
        item = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if item["arch"] != "bilstm" or item["geometry"] != [FPS, HEIGHT, WIDTH] or item["vocab"] != VOCAB:
            raise ValueError("Incompatible checkpoint geometry or vocabulary.")
        self.base = GridNet("bilstm")
        self.base.load_state_dict(item["model"], strict=True)
        self.base.eval().requires_grad_(False)
        self.lower, self.upper = [split_layer(self.base.rnn, i) for i in (0, 1)]
        self.epoch = item.get("epoch")

    @torch.no_grad()
    def encode(self, frames):
        if frames.shape != (FRAMES, HEIGHT, WIDTH) or frames.dtype != np.uint8:
            raise ValueError("Expected 75 grayscale 48 x 96 frames.")
        return visual(self.base, frames)

    def logits(self, features, adapter=None):
        base = self.base
        if adapter is None:
            return base.head(base.rnn(base.project(features))[0])
        if adapter.visual is None:
            z = base.project(features)
        else:
            z = base.project[0](features) + RESIDUAL_SCALE * adapter.visual(features)
            for i in (1, 2, 3):
                z = base.project[i](z)
        if adapter.film is not None:
            z = adapter.film(z)
        if adapter.middle is None and adapter.temporal is None:
            return base.head(base.rnn(z)[0])
        z = self.lower(z)[0]
        if adapter.middle is not None:
            z = adapter.middle(z)
        if adapter.temporal is not None:
            residual = adapter.temporal(F.layer_norm(z, (256,)).transpose(1, 2))
            z = z + RESIDUAL_SCALE * residual.transpose(1, 2)
        return base.head(self.upper(z)[0])

    @torch.inference_mode()
    def predict(self, features, adapter=None):
        # Only pool views of this same take, aligned in time.
        views = self.logits(features, adapter).log_softmax(-1)
        if len(views) == 1:
            lp = views[0]
        elif len(views) == 2:
            lp = torch.logaddexp(views[0], views[1]) - np.log(2.0)
        else:
            raise ValueError("Expected one take or a take and its horizontal flip.")
        if not torch.isfinite(lp).all():
            raise ValueError("Invalid model output.")
        return decode(lp.argmax(-1).tolist()), beam_decode(lp, grid=True)

    def restore(self, saved):
        if saved["weights_sha256"] != self.sha:
            raise ValueError("This profile belongs to another checkpoint.")
        adapter = Adapter(saved["settings"]["variant"])
        adapter.load_state_dict(saved["adapter"], strict=True)
        return adapter.eval()

    def fit(self, examples, progress=None):
        """Reproduce the validation-selected optimizer using this person's labeled features."""
        n = len(examples)
        if n not in self.recipes:
            raise ValueError(f"Fit at one of the saved label budgets {sorted(self.recipes)}.")
        recipe = self.recipes[n]
        adapter = Adapter(recipe["variant"])
        x = torch.cat(examples)
        targets = torch.tensor([[WORD_ID[w] for w in phrase.split()] for phrase in ENROLL[:n]])
        ilen, tlen = torch.full((n,), FRAMES), torch.full((n,), 6)
        opt = torch.optim.Adam(adapter.parameters(), lr=self.hp["lr"])
        for step in range(recipe["steps"]):
            opt.zero_grad(set_to_none=True)
            logp = self.logits(x, adapter).log_softmax(-1).transpose(0,1).contiguous()
            loss = F.ctc_loss(logp, targets, ilen, tlen) + self.hp["penalty"] * adapter.penalty()
            loss.backward()
            nn.utils.clip_grad_norm_(adapter.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if progress:
                progress(step+1, recipe["steps"])
        return dict(weights_sha256=self.sha, settings=recipe, shots=n,
                    support=ENROLL[:n], adapter=adapter.state_dict())
