"""Exercise CPU inference on a short, single-speaker clip without camera access."""
import argparse
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from english_vsr import EnglishReader, decode, timeline, video_samples


def checks():
    vocab=["<blank>","\u2581HEL","LO","\u2581THERE","<eos>"]
    assert decode([1,1,2,2,0,3,4],vocab)=="HELLO THERE"
    assert decode([1,0,1,0,0,4],vocab)=="HEL HEL"
    assert decode([0,0,4],vocab)==""
    for fps in (15,25,30,60):
        times=np.arange(3*fps)/fps
        ids=timeline(times,3)
        assert len(ids)==75 and np.abs(times[ids]-np.arange(75)/25).max()<.04
    for times,seconds in [([],1),([0,.1],.1),([0,.9],1),([0,1],13)]:
        try:
            timeline(times,seconds)
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")


def check_window(path):
    import tkinter as tk
    from english_live import App
    root=tk.Tk()
    root.withdraw()
    app=App(root)
    def wait():
        end=time.monotonic()+45
        while app.future and time.monotonic()<end:
            root.update()
            time.sleep(.025)
        assert not app.future, "Processing timed out"
    try:
        wait()
        assert app.reader, app.status.get()
        with patch('english_live.filedialog.askopenfilename',return_value=path):
            app.open_file()
        wait()
        assert app.details.get() and app.strip.image, app.status.get()
        expected=app.words.get()
        samples,duration=video_samples(path)
        app.camera=SimpleNamespace(latest=(time.monotonic(),samples[0][1]),error=None,
            arm=lambda _:None,finish=lambda:(samples,duration),stop=SimpleNamespace(set=lambda:None))
        app.record()
        assert app.start
        app.cancel()
        assert app.start is None
        app.record()
        app.start=time.monotonic()-duration
        app.record()
        wait()
        assert app.words.get()==expected and app.details.get(),app.status.get()
        print("Window, file, cancel and simulated recording passed. No camera opened.")
    finally:
        app.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("--window",action="store_true")
    args=parser.parse_args()
    checks()
    if args.window:
        check_window(args.clip)
    else:
        reader=EnglishReader()
        try:
            result=reader.file(args.clip)
            assert result.strip.shape==(88,528)
            print(result.text or "(no words detected)",result.compute)
        finally:
            reader.close()
