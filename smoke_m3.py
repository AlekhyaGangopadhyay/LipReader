"""Check M3 on the CPU with synthetic videos and a cache created by M1."""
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
import m3_infer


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
    prepared = ctx["crop_dir"]
    baseline = folder/"baseline"
    baseline.mkdir()
    ctx["write_csv"](baseline/"splits.csv", ctx["meta"]["rows"])
    torch.save(dict(arch="bilstm", vocab=ctx["VOCAB"], geometry=[25,48,96],
                    fixed=(0,0,1,1), model=ctx["GridNet"]().state_dict()), baseline/"m1_bilstm_best.pt")
    ctx.clear()
    gc.collect()

    nb = json.loads(Path("m3_mstcn_kaggle.ipynb").read_text(encoding="utf8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    for i, source in cells.items():
        compile(source, f"cell{i}", "exec")
    settings = cells[2].replace('"/kaggle/input"', repr(str(root))).replace(
        '"/kaggle/working"', repr(str(folder))).replace('tempfile.gettempdir()', repr(str(folder))).replace(
        'torch.cuda.is_available()', 'False').replace('PREPARE_ONLY = False', 'PREPARE_ONLY = True')
    exec(settings, ctx)
    ctx.update(FIXED_BOX=(0, 0, 1, 1), EPOCHS=2, SESSION_END=1, BATCH=2,
               SPEED_PROB=1., TIME_MASK_PROB=1., WORK=root/"read_only_dataset")
    for i, source in cells.items():
        if i > 2:
            exec(source, ctx)
    assert ctx["crop_dir"].name.startswith("m3_crops_")
    assert ctx["WORK"] == folder and not (root/"read_only_dataset").exists()
    np.testing.assert_array_equal(ctx["pixels"], np.load(prepared/"clips.npy"))
    ctx.update(ROOT=folder/"no_raw_dataset", PREPARED_DIR=prepared, PREPARE_ONLY=False)
    for i, source in cells.items():
        if i >= 7:
            exec(source, ctx)
    assert len(ctx["history"]) == 1 and len(ctx["results"]) == 3
    first = ctx["OUT"]
    ctx.update(WORK=folder/"resumed", RESUME_DIR=first, SESSION_END=2, RUN_TEST=True, VIDEO=video,
               BASELINE_DIR=baseline)
    for i, source in cells.items():
        if i >= 7:
            exec(source, ctx)
    assert len(ctx["history"]) == 2 and len(ctx["results"]) == 12
    assert ctx["baseline_verified"] and ctx["complete"] and ctx["baseline_tag"] == "M1"
    with zipfile.ZipFile(ctx["bundle"]) as z:
        assert {"m3_mstcn_best.pt", "comparison.csv", "M3_test_grid_beam.csv"} <= set(z.namelist())
        assert "clips.npy" not in z.namelist()
    trained, _ = ctx["load_model"](ctx["BEST"])
    local, _ = m3_infer.load_model(ctx["BEST"])
    with torch.inference_mode():
        for frames in [1, 27, 75]:
            x = torch.randn(2, frames, 48, 96)
            logits = trained(x)
            assert logits.shape == (2, frames, 52)
            torch.testing.assert_close(logits, local(x))
    assert len(trained.temporal) == 4
    for i, block in enumerate(trained.temporal):
        assert [b.kernel_size[0] for b in block.branches] == [3, 5, 7]
        assert all(b.dilation == (2**i,) for b in block.branches)
    assert not any(isinstance(m, torch.nn.RNNBase) for m in trained.modules())
    ctx.clear()
    gc.collect()
    print("M3 smoke test passed")


if __name__ == "__main__":
    directory = Path.cwd() / ("m3_smoke_" + uuid.uuid4().hex)
    directory.mkdir()
    try:
        check(directory)
    finally:
        if directory.resolve().parent == Path.cwd() and directory.name.startswith("m3_smoke_"):
            shutil.rmtree(directory)
