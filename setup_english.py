"""Fetch the four public research assets. Verify each asset before use."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import os
import tempfile

MODELS = Path(__file__).resolve().parent / "english_models"
HF = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/"
MP = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/"
AV = "https://raw.githubusercontent.com/mpc001/auto_avsr/main/preparation/detectors/mediapipe/"
FILES = {
    "tokens.json": (HF, "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c"),
    "lipread_ctc.int8.onnx": (HF, "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b"),
    "blaze_face_short_range.tflite": (MP, "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"),
    "20words_mean_face.npy": (AV, "dbf68b2044171e1160716df7c53e8bbfaa0ee8c61fb41171d04cb6092bb81422"),
}


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}. Check the model source.")


def prepare(folder=MODELS, download=False):
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    for name, (prefix, checksum) in FILES.items():
        path = folder / name
        if path.is_file():
            verify(path, checksum)
            continue
        if not download:
            raise FileNotFoundError(f"Missing {name}. Run setup_english.py first.")
        print("Downloading", name, flush=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as out, urlopen(prefix + name, timeout=120) as response:
                for chunk in iter(lambda: response.read(1024**2), b""):
                    out.write(chunk)
            verify(Path(tmp), checksum)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return folder


if __name__ == "__main__":
    print("Verified English research models in", prepare(download=True))
