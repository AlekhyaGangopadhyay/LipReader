"""Exercise M8 against synthetic GRID splits, weights, crops and raw clips on CPU."""
import csv
import gc
import itertools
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


def code_cells(file):
    cells = json.loads(Path(file).read_text(encoding="utf8"))["cells"]
    return {i: "".join(c["source"]) for i, c in enumerate(cells) if c["cell_type"] == "code"}


def check_plans(ctx, cells):
    """Check support prefixes against the original M6 sampler with full-size draws."""
    ctx = ctx.copy()
    ctx.update(rows=[dict(video=str(i), speaker="s14", split="val", ref=" ".join(phrase))
                     for i, phrase in enumerate(itertools.islice(itertools.product(*ctx["SLOTS"]), 1000))],
               key=lambda r: r["video"])
    exec(cells[7].split("protocol = dict")[0], ctx)
    m7 = ctx["plan"]("s14")
    ctx["SHOTS"] = (1, 5, 10, 20, 50)
    m6 = code_cells("m6_fewshot_kaggle.ipynb")
    exec(m6[15].split("\nif QUICK_CHECK:")[0], ctx)
    q, trials = ctx["plan_trials"]("s14")
    assert m7["query"] == q and len(q) == 500
    assert [t[:50] for t in m7["trials"]] == trials
    assert len(m7["tune"]) == 100 and all(len(t) == 100 for t in m7["trials"])


def run(folder):
    cells = code_cells("m8_spatiotemporal_kaggle.ipynb")
    for i, code in cells.items():
        compile(code, f"cell{i}", "exec")
    root = folder/"input"
    work = folder/"working"
    crops = root/"crops"
    crops.mkdir(parents=True)
    settings = cells[1].replace('"/kaggle/input"', repr(str(root))).replace(
        '"/kaggle/working"', repr(str(work))).replace("torch.cuda.is_available()", "False")
    ctx = {}
    exec(settings, ctx)
    exec(cells[3], ctx)
    check_plans(ctx, cells)
    rows = []
    for split, speakers in [("train", ["s3"]), ("val", ["s14", "s25", "s4"]),
                            ("test", ["s1", "s2", "s20", "s22"])]:
        for speaker in speakers:
            for i in range(8):
                rows.append(dict(speaker=speaker, split=split, ref=f"bin blue at {chr(97+i)} one now",
                                 video=f"{speaker}/{i}.avi"))
    data = np.random.default_rng(42).integers(0, 256, (len(rows),75,48,96), dtype=np.uint8)
    np.save(crops/"clips.npy", data)
    meta = dict(config=dict(geometry=[75,25,48,96], vocab=VOCAB, fixed=[0,0,1,1], pilot=False),
                count=len(rows), rows=[dict(r,index=i) for i,r in enumerate(rows)])
    meta["hash"] = ctx["digest"](meta["rows"])
    (crops/"manifest.json").write_text(json.dumps(meta))
    model = GridNet("bilstm").eval()
    weights = dict(model=model.state_dict(), arch="bilstm", epoch=11, fixed=(0,0,1,1),
                   geometry=[25,48,96], vocab=VOCAB)
    tmp = folder/"m1_bilstm_best.pt"
    torch.save(weights, tmp)
    with (folder/"splits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(root/"m7_val_synthetic.zip", "w") as z:
        z.writestr("selection.json",json.dumps({"choice": {"lr":.01, "penalty":.001, "steps":50}}))
        z.write(tmp, "base/"+tmp.name)
        z.write(folder/"splits.csv", "base/splits.csv")
        z.writestr("base/config.json", json.dumps({"manifest":meta["hash"]}))
    small = dict(SHOTS=(1,2), PRIMARY=2, REPEATS=2, TUNE_CLIPS=1, STEP_GRID=(1,2),
                 M7=dict(lr=.01, steps=2, penalty=.001))
    ctx.update(small)
    for i, code in cells.items():
        if i >= 5:
            exec(code, ctx)
    assert ctx["PREPARED_DIR"] == crops and len(ctx["detail"]) == 3*(2+12*2*2)
    assert len(ctx["paired"]) == 20 and len(ctx["queries"]) == 12
    assert ctx["counts"] == {"M7":512, "M8-A":1024, "M8-B":12288, "M8-C":8752, "M8-D":21040}
    assert len(ctx["search_rows"]) == 3*2*2*5*2
    fitted = torch.load(ctx["fit_path"]("s14", 1, 2), map_location="cpu", weights_only=True)
    for v in ctx["VARIANTS"]:
        state = fitted["settings"][(v,2)]["state"]
        initial = ctx["Adapter"](v).state_dict()
        for key in state:
            assert not torch.equal(state[key], initial[key]), f"{v} failed to update {key}"
    for name, tensor in model.state_dict().items():
        assert torch.equal(ctx["base"].state_dict()[name], tensor)
    val = ctx["bundle"]
    with zipfile.ZipFile(val) as z:
        assert {"selection.json","predictions.csv","paired_comparison.csv","search_ranking.csv",
                "adapters/s14_k2_r1.pt", "base/m1_bilstm_best.pt"} <= set(z.namelist())
    before = ctx["detail"].copy()
    exec(cells[13], ctx)
    assert ctx["detail"].equals(before)
    choice = ctx["choices"]
    ctx.clear()
    gc.collect()
    exec(settings.replace("RUN_TEST = False", "RUN_TEST = True").replace(
        "VALIDATION_RUN = None", f"VALIDATION_RUN = Path({str(val)!r})"), ctx)
    ctx.update(small)
    raw = root/"raw"
    ctx["RAW_ROOT"] = raw
    for r in rows:
        if r["split"] != "test":
            continue
        path = raw/r["video"]
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),25,(96,48))
        assert writer.isOpened()
        for t in range(75):
            writer.write(np.full((48,96,3),100+t,np.uint8))
        writer.release()
    for i, code in cells.items():
        if i == 7:
            try:
                exec(code, dict(ctx, SEED=17))
            except ValueError as exc:
                assert "validation bundle" in str(exc)
            else:
                raise AssertionError("An incompatible validation selection was accepted")
        if i >= 3:
            exec(code, ctx)
    assert not ctx["tuning_rows"] and not (ctx["OUT"]/"search_ranking.csv").exists()
    assert ctx["choices"] == choice and ctx["BASE_RUN"] == val
    assert set(ctx["detail"].speaker) == {"s1","s2","s20","s22"}
    assert len(ctx["detail"]) == 4*(2+12*2*2)
    ctx.clear()
    gc.collect()
    print("M8 synthetic validation, cache reuse and locked test passed")


if __name__ == "__main__":
    folder = Path.cwd()/("m8_smoke_"+uuid.uuid4().hex)
    folder.mkdir()
    try:
        run(folder)
    finally:
        if folder.resolve().parent == Path.cwd() and folder.name.startswith("m8_smoke_"):
            shutil.rmtree(folder)
