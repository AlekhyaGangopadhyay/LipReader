"""Exercise M6 on synthetic GRID-format clips without Kaggle or trained weights."""
import csv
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
from grid_infer import GridNet, VOCAB


def check_from_scratch(folder, cells):
    root = folder/"new_input"
    work = folder/"new_output"
    raw = root/"grid-corpus-dataset-for-training-lipnet"/"data"
    for i in range(1, 4):
        videos = raw/f"s{i}_processed"
        labels = raw/"alignments"/f"s{i}"
        videos.mkdir(parents=True)
        labels.mkdir(parents=True)
        for k, color in enumerate(("blue", "green", "white", "red")):
            writer = cv2.VideoWriter(str(videos/f"clip{k}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96,48))
            assert writer.isOpened()
            for t in range(75):
                writer.write(np.full((48,96,3),i*40+t+k,np.uint8))
            writer.release()
            words = f"sil bin {color} at c two soon sil".split()
            (labels/f"clip{k}.align").write_text("".join(
                f"{j*1000} {(j+1)*1000} {word}\n" for j, word in enumerate(words)))
    (videos/"bad.avi").write_bytes(b"bad")
    (labels/"bad.align").write_text("malformed alignment")
    settings = cells[1].replace('"/kaggle/input"', repr(str(root))).replace(
        '"/kaggle/working"', repr(str(work))).replace('tempfile.gettempdir()', repr(str(folder))).replace(
        'torch.cuda.is_available()', 'False').replace('QUICK_CHECK = False','QUICK_CHECK = True')
    ctx = {}
    exec(settings, ctx)
    ctx.update(FIXED_BOX=(0,0,1,1), BATCH=2, EPOCHS=2, BENCHMARK_CPU=False)
    training_steps = []
    for i, code in cells.items():
        if i == 11:
            # Simulate a stop after the first batch. Saved rows must bypass re-reading.
            stream = ctx["first_epoch_batches"]()
            next(stream)
            stream.close()
            partial = ctx["crop_dir"]/"partial.json"
            saved = json.loads(partial.read_text())["done"]
            assert len(saved) == 2 and not ctx["manifest_path"].exists()
            original_read = ctx["parse_align"]
            def check_read(path):
                assert path.stem not in {Path(r["video"]).stem for r in saved} or path.parent.name != "s3"
                return original_read(path)
            ctx["parse_align"] = check_read
            original_losses = ctx["losses"]
            def check_step(model, batch, training):
                if training:
                    training_steps.append(ctx["manifest_path"].exists())
                return original_losses(model, batch, training)
            ctx["losses"] = check_step
        if i > 1:
            exec(code, ctx)
    assert training_steps == [False, False, True, True]
    assert len(ctx["meta"]["rejected"]) == 1 and not partial.exists()
    assert [len(ctx["parts"][s]) for s in ("train", "val", "test")] == [4, 4, 4]
    assert ctx["TRAIN_BASE"] and len(ctx["history"]) == 2
    assert ctx["SHOTS"] == (1,) and ctx["base_epoch"] in (1, 2) and ctx["LAST"].is_file()
    assert all(not p.requires_grad for p in ctx["base"].parameters())
    assert ctx["backup"].is_file() and ctx["bundle"].is_file()
    with zipfile.ZipFile(ctx["bundle"]) as z:
        assert {"base/m1_bilstm_best.pt", "base/history.csv", "base/splits.csv",
                "base/validation_scores.csv", "comparison.csv"} <= set(z.namelist())
        assert z.read("base/m1_bilstm_best.pt") == ctx["BEST"].read_bytes()
    previous, crops = ctx["bundle"], ctx["crop_dir"]
    ctx.clear()
    gc.collect()
    exec(settings, ctx)
    ctx.update(BASE_RUN=previous, PREPARED_DIR=crops, BENCHMARK_CPU=False)
    for i, code in cells.items():
        if i > 1:
            exec(code, ctx)
    assert not ctx["TRAIN_BASE"] and "history" not in ctx and len(ctx["results"]) == 4
    ctx.clear()
    gc.collect()
    print("Raw GRID to BiLSTM to M6 and combined ZIP reload passed")


def run(folder):
    nb = json.loads(Path("m6_fewshot_kaggle.ipynb").read_text(encoding="utf8"))
    cells = {i: "".join(c["source"]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"}
    for i, src in cells.items():
        compile(src, f"cell{i}", "exec")
    check_from_scratch(folder, cells)
    root = folder/"input"
    work = folder/"working"
    settings = cells[1].replace('"/kaggle/input"', repr(str(root))).replace(
        '"/kaggle/working"', repr(str(work))).replace("torch.cuda.is_available()", "False")
    ctx = {}
    exec(settings.replace("QUICK_CHECK = False", "QUICK_CHECK = True"), ctx)
    exec(cells[3], ctx)
    model = GridNet("bilstm").eval()
    weights = dict(model=model.state_dict(), arch="bilstm", epoch=2, fixed=(0,0,1,1),
                   geometry=[25,48,96], vocab=VOCAB)
    saved = root/"m1_run_synthetic"
    cache = root/"m1_crops_synthetic"
    saved.mkdir(parents=True)
    cache.mkdir()
    rows = []
    for split, speakers in [("val", ["s4", "s14", "s25"]), ("test", ["s1", "s2", "s20", "s22"]),
                            ("train", ["s3"])]:
        for speaker in speakers:
            for i in range(102 if speaker == "s4" else 6):
                words = f"bin green at {chr(97 + i//10)} {ctx['SLOTS'][4][i%10]} now"
                rows.append(dict(speaker=speaker, split=split, ref=words, video=f"{speaker}/{i}.avi"))
    with (saved/"splits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(weights, saved/"m1_bilstm_best.pt")
    torch.save(weights, saved/"bilstm_best.pt")
    data = np.random.default_rng(42).integers(0,256,(len(rows),75,48,96),dtype=np.uint8)
    np.save(cache/"clips.npy", data)
    meta = dict(config=dict(geometry=[75,25,48,96], vocab=VOCAB, fixed=[0,0,1,1], pilot=False),
                count=len(rows), rows=[dict(r,index=i) for i,r in enumerate(rows)])
    meta["hash"] = ctx["digest"](meta["rows"])
    (cache/"manifest.json").write_text(json.dumps(meta))
    (saved/"config.json").write_text(json.dumps({"manifest":meta["hash"]}))
    artifact = root/"m1_run_synthetic.zip"
    with zipfile.ZipFile(artifact,"w") as z:
        for name in ["config.json","splits.csv","m1_bilstm_best.pt"]:
            z.write(saved/name, "nested/"+name)
    ctx["BASE_RUN"] = artifact
    for i, src in cells.items():
        if i >= 5:
            exec(src,ctx)
    assert ctx["PREPARED_DIR"] == cache
    assert len(ctx["detail"]) == 12 and ctx["summary"]["shots"].max() == 50
    assert ctx["detail"].n.eq(16).all()
    assert ctx["summary"].query("shots == 0").wer_reduction_pp.eq(0).all()
    for key, value in model.state_dict().items():
        assert torch.equal(ctx["base"].state_dict()[key], value)
    assert not torch.equal(ctx["example"].gamma, torch.ones(256))
    with zipfile.ZipFile(ctx["bundle"]) as z:
        assert {"comparison.csv","cpu_latency.csv","adapters/s4_k50_r1.pt","predictions.csv"} <= set(z.namelist())
    # Exercise the raw fallback and final split using tiny trials and a directory checkpoint.
    ctx.clear()
    gc.collect()
    exec(settings.replace('BASE = "M1"', 'BASE = "L2S21"').replace(
        "RUN_TEST = False","RUN_TEST = True").replace("SHOTS = (1, 5, 10, 20, 50)", "SHOTS = (1, 2)"),ctx)
    raw = root/"raw"
    ctx.update(RAW_ROOT=raw, REPEATS=2, STEPS=1, GRID_BEAM=False, BENCHMARK_CPU=False)
    for r in rows:
        if r["split"] != "test":
            continue
        path = raw/r["video"]
        path.parent.mkdir(parents=True,exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96,48))
        assert writer.isOpened()
        for t in range(75):
            writer.write(np.full((48,96,3),40+t,np.uint8))
        writer.release()
    ctx.update(VIDEO=raw/"s1/0.avi", ADAPTER_NAME="s1_k1_r1.pt")
    for i, src in cells.items():
        if i >= 3:
            exec(src,ctx)
    assert ctx["BASE_RUN"] == saved and ctx["pixels"] is None
    assert len(ctx["detail"]) == 4*5 and len(ctx["summary"]) == 3
    assert set(ctx["detail"]["speaker"]) == {"s1","s2","s20","s22"}
    assert ctx["summary"]["repeats"].tolist() == [1,2,2]
    assert ctx["summary"].iloc[1]["wer_sd"] >= 0
    ctx.clear()
    gc.collect()
    print("M6 smoke test passed")


if __name__ == "__main__":
    folder = Path.cwd()/("m6_smoke_"+uuid.uuid4().hex)
    folder.mkdir()
    try:
        run(folder)
    finally:
        if folder.resolve().parent == Path.cwd() and folder.name.startswith("m6_smoke_"):
            shutil.rmtree(folder)
