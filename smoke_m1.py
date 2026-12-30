"""Synthetic CPU integration check for m1_bilstm_kaggle.ipynb."""
import gc
import json
import os
from pathlib import Path
import shutil
import uuid
import zipfile

os.environ["MPLBACKEND"] = "Agg"
import cv2
import numpy as np
import torch
import grid_infer


def check(folder):
    torch.set_num_threads(3)
    root = folder/"input"
    for i in range(1, 4):
        (root/f"s{i}").mkdir(parents=True)
        labels = root/"alignments"/f"s{i}"
        labels.mkdir(parents=True)
        for j, color in enumerate(("blue", "red")):
            video = root/f"s{i}"/f"sample{j}.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 48))
            assert writer.isOpened()
            for t in range(75):
                writer.write(np.full((48, 96, 3), 40*i+t+j, np.uint8))
            writer.release()
            words = ["sil", "bin", color, "at", "x", "two", "soon", "sil"]
            (labels/f"sample{j}.align").write_text("".join(
                f"{k*1000} {(k+1)*1000} {word}\n" for k, word in enumerate(words)))
    nb = json.loads(Path("m1_bilstm_kaggle.ipynb").read_text(encoding="utf8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    for i, source in cells.items():
        compile(source, f"cell{i}", "exec")
    settings = cells[2].replace('"/kaggle/input"', repr(str(root))).replace(
        '"/kaggle/working"', repr(str(folder))).replace('tempfile.gettempdir()', repr(str(folder))).replace(
        'torch.cuda.is_available()', 'False').replace('PREPARE_ONLY = False', 'PREPARE_ONLY = True')
    ctx = {}
    exec(settings, ctx)
    # Simulate a stale WORK value pointing to an attached dataset in Kaggle.
    ctx["WORK"] = root / "read_only_dataset"
    ctx.update(FIXED_BOX=(0, 0, 1, 1), EPOCHS=2, SESSION_END=1, BATCH=2, SPEED_PROB=1., TIME_MASK_PROB=1.)
    for i, source in cells.items():
        if i > 2:
            exec(source, ctx)
    assert len(ctx["pixels"]) == 6 and "history" not in ctx
    assert ctx["WORK"] == folder and ctx["crop_dir"].parent == folder
    assert not (root/"read_only_dataset").exists()
    ctx.update(ROOT=folder/"no_raw_dataset", PREPARED_DIR=ctx["crop_dir"], PREPARE_ONLY=False)
    for i, source in cells.items():
        if i >= 7:
            exec(source, ctx)
    assert len(ctx["history"]) == 1 and len(ctx["results"]) == 3
    first = ctx["OUT"]
    baseline = folder/"baseline"
    baseline.mkdir()
    shutil.copyfile(first/"splits.csv", baseline/"splits.csv")
    # A compatible checkpoint in the old format also exercises baseline comparison.
    torch.save(dict(arch="bilstm", vocab=grid_infer.VOCAB, geometry=[25,48,96],
                    fixed=(0,0,1,1), model=grid_infer.GridNet("bilstm").state_dict()), baseline/"bilstm_best.pt")
    ctx.update(WORK=folder/"resumed", RESUME_DIR=first, SESSION_END=2, RUN_TEST=True, VIDEO=video,
               BASELINE_DIR=baseline)
    for i, source in cells.items():
        if i >= 7:
            exec(source, ctx)
    assert len(ctx["history"]) == 2 and len(ctx["results"]) == 12
    assert ctx["baseline_verified"] and ctx["complete"]
    with zipfile.ZipFile(ctx["bundle"]) as z:
        assert {"m1_bilstm_best.pt", "comparison.csv", "M1_test_grid_beam.csv"} <= set(z.namelist())
        assert "clips.npy" not in z.namelist()
    grid_infer.load_model(ctx["BEST"])
    for ids, expected, grid in [
        ([1,1,0,1,0], "bin bin", False),
        ([1,1,5,9,13,38,51], "bin blue at a zero soon", True),
        ([0,0,0,0,0,0], "", False)]:
        logp = torch.full((len(ids), 52), -20.)
        logp[range(len(ids)), ids] = 0.
        assert ctx["beam_decode"](logp, grid=grid) == expected
    ctx.clear()
    gc.collect()
    print("M1 smoke test passed")


if __name__ == "__main__":
    directory = Path.cwd() / ("m1_smoke_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        check(directory)
    finally:
        if directory.resolve().parent == Path.cwd() and directory.name.startswith("m1_smoke_"):
            shutil.rmtree(directory)
