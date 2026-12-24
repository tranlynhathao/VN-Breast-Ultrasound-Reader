import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bus.picture import square, trim  # noqa: E402
from bus import reading  # noqa: E402


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("size", [(437, 310), (200, 180), (256, 256)])
def test_browser_resizes_like_training(size):
    rgb = np.random.default_rng(0).integers(0, 256, (size[1], size[0], 3), np.uint8)
    rgba = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    js = f"""import {{gray,square}} from '{(ROOT / "web/lib/picture.js").as_uri()}';
    const b=[];for await (const c of process.stdin) b.push(c);
    process.stdout.write(square(gray(new Uint8Array(Buffer.concat(b)),{size[0]},{size[1]}),{size[0]},{size[1]},256));"""
    out = subprocess.run(["node", "--input-type=module", "-e", js], input=rgba.tobytes(), capture_output=True, check=True).stdout
    mine = np.frombuffer(out, np.uint8).reshape(256, 256).astype(int)
    assert np.abs(mine - square(Image.fromarray(rgb), 256).astype(int)).max() <= 1


def node(js: str, data: bytes) -> bytes:
    return subprocess.run(["node", "--input-type=module", "-e", js], input=data, capture_output=True, check=True).stdout


READ = "const b=[];for await (const c of process.stdin) b.push(c);const raw=Buffer.concat(b);"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("box", [(0, 256, 0, 256), (30, 201, 17, 250), (100, 110, 100, 110), (0, 0, 0, 0)])
def test_browser_trims_like_training(box):
    picture = np.zeros((256, 256), np.uint8)
    top, bottom, left, right = box
    picture[top:bottom, left:right] = np.random.default_rng(1).integers(0, 256, (bottom - top, right - left), np.uint8)
    js = f"""import {{trim}} from '{(ROOT / "web/lib/picture.js").as_uri()}';{READ}
    process.stdout.write(new Uint8Array(trim(new Uint8Array(raw),256).buffer));"""
    mine = np.frombuffer(node(js, picture.tobytes()), np.float32).reshape(256, 256)
    assert np.abs(mine - trim(picture)).max() < 1e-4


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_browser_reads_evidence_like_training():
    prob = np.random.default_rng(2).random((64, 64)).astype(np.float32) ** 3
    js = f"""import {{evidence,lesion}} from '{(ROOT / "web/lib/decide.js").as_uri()}';{READ}
    const prob=new Float32Array(raw.buffer,raw.byteOffset,raw.length/4);
    const {{mask,share}}=lesion(prob,64,0.5);process.stdout.write(JSON.stringify(evidence(prob,mask,share,1.5)));"""
    theirs = json.loads(node(js, prob.tobytes()))
    ours = reading.evidence(prob, 1.5, 0.5)
    assert all(abs(theirs[k] - ours[k]) < 1e-5 for k in theirs)
