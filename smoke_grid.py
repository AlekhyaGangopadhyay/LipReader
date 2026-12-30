"""CPU smoke test of the Kaggle cells using synthetic videos and alignments."""
import json
import os
import shutil
import uuid
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import grid_infer as live
import cv2
import torch
import numpy as np


def check_notebook(folder):
    torch.set_num_threads(3)
    root = folder/"input"
    for i in range(1, 4):
        (root/f"s{i}").mkdir(parents=True)
        labels = root/"alignments"/f"s{i}"
        labels.mkdir(parents=True)
        for j, color in enumerate(("blue", "red", "white")):
            video = root/f"s{i}"/f"sample{j}.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 48))
            assert writer.isOpened()
            for t in range(75):
                writer.write(np.full((48, 96, 3), 40*i+t+j, np.uint8))
            writer.release()
            words = ["sil", "bin", color, "at", "x", "two", "soon", "sil"]
            (labels/f"sample{j}.align").write_text("".join(
                f"{k*1000} {(k+1)*1000} {word}\n" for k, word in enumerate(words)))
    nb = json.loads(Path("grid_kaggle.ipynb").read_text(encoding="utf8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    assert Path("grid_infer.py").read_text(encoding="utf8").startswith(cells[2].strip())
    for i, s in cells.items():
        compile(s, f"cell{i}", "exec")
    cells[3] = cells[3].replace('"/kaggle/input"', repr(str(root))).replace(
        'PILOT = False', 'PILOT = True').replace('8, 2', '2, 0').replace(
        '1 if PILOT', '2 if PILOT').replace('STOP_AFTER_EPOCH = None', 'STOP_AFTER_EPOCH = 1').replace(
        'FIXED_BOX = None', 'FIXED_BOX = (0,0,1,1)').replace(
        'tempfile.gettempdir()', repr(str(folder))).replace(
        'torch.cuda.is_available()', 'False')
    cells[8] = cells[8].replace('"/kaggle/working"', repr(str(folder)))
    ctx = {}
    for i, code in cells.items():
        if i == 13:
            # Resume in a fresh output folder, as in a second Kaggle session.
            first = ctx["OUT"]
            assert all(len(h) == 1 for h in ctx["histories"].values())
            ctx["RESUME_DIR"] = first
            ctx["OUT"] = folder/"resumed"
            ctx["OUT"].mkdir()
            for file in ("config.json", "splits.csv"):
                shutil.copyfile(first/file, ctx["OUT"]/file)
            ctx["SESSION_END"] = 2
            exec(cells[11], ctx)
            assert all(len(h) == 2 for h in ctx["histories"].values())
            ctx["RUN_TEST"] = True
        exec(code, ctx)
    out = ctx["OUT"]
    assert len(ctx["results"]) == 4
    assert len(list(ctx["CACHE"].glob("*.npy"))) == 9
    assert all(len({r["speaker"] for r in p}) == 1 for p in ctx["parts"].values())
    assert ctx["scores"]([{"ref":"a b", "pred":"a"}])["wer"] == 50
    assert ctx["decode"]([1, 1, 0, 1, 51]) == "bin bin soon"
    assert out.with_suffix(".zip").exists()
    for arch in ("gru", "bilstm"):
        assert ctx["train"](arch) == ctx["histories"][arch]
        model, box = live.load_model(out/f"{arch}_best.pt")
        pred = ctx["predict_video"](video, arch)
        x = live.normalize(torch.from_numpy(live.read_video(video, box)))[None]
        with torch.inference_mode():
            seq = model(x)
            assert pred == live.decode(seq[0].argmax(-1).tolist())
            if arch == "gru":
                chunks, state = [], None
                for chunk in x.split(1, 1):
                    z, state = model.stream(chunk, state)
                    chunks.append(z)
                torch.testing.assert_close(torch.cat(chunks, 1), seq, atol=1e-5, rtol=1e-4)
    ctx["ROOT"] = root
    for i in (2, 3):
        (root/f"s{i}").rename(folder/f"s{i}")
    exec(cells[5], ctx)
    assert len({r["ref"] for sub in ctx["parts"].values() for r in sub}) == 3
    assert "prompt-disjoint" in ctx["protocol"]
    print("Smoke test passed")


if __name__ == "__main__":
    directory = Path.cwd() / ("grid_smoke_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        check_notebook(directory)
    finally:
        if directory.resolve().parent == Path.cwd() and directory.name.startswith("grid_smoke_"):
            shutil.rmtree(directory)
