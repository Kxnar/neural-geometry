"""Browser downloads against the repository encoders and readers (tests.check_live)."""

import base64
from collections import Counter
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np
import torch
from playwright.sync_api import expect

from neural_geometry.adaptive_chebyshev import AdaptiveField, decode, encode

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 2e-6
MESH = b"v 0 0 0\nv 0 0 1\nv 0 1 0\nv 1 0 0\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 4 3 2\n"


def cpp_values(program, path, points):
    # sample prints nine significant digits, enough to round-trip binary32.
    values = []
    for start in range(0, len(points), 192):
        args = [format(x, ".9g") for x in points[start : start + 192].ravel()]
        result = subprocess.run(
            [program, path, *args], capture_output=True, check=True, text=True
        )
        values.extend(float(line.split()[0]) for line in result.stdout.splitlines())
    return np.array(values, np.float32)


def drop(page, name, blob):
    page.evaluate(
        """([name,base64])=>{
        const bytes=Uint8Array.from(atob(base64),c=>c.charCodeAt(0));
        const dt=new DataTransfer();
        dt.items.add(new File([bytes],name));
        dispatchEvent(new DragEvent('drop',{dataTransfer:dt}));
    }""",
        [name, base64.b64encode(blob).decode()],
    )


def save(page, folder):
    expect(page.locator("#save")).to_be_visible(timeout=30000)
    with page.expect_download() as download:
        page.click("#save")
    file = download.value
    assert file.suggested_filename.endswith(".ngac")
    path = folder / file.suggested_filename
    file.save_as(path)
    return path


def verify(page, program, path):
    blob = path.read_bytes()
    assert 24 < len(blob) <= 65536
    levels, degree, step, growth = decode(blob)
    assert sum(len(v) for v, _, _ in levels) == 633
    # The independent Python writer selects the same models, escape bytes,
    # lane ordering and checksum given these quantized coefficients.
    assert encode(levels, degree, step, growth) == blob
    data = page.evaluate("""async()=>{
        const {decode}=await import('./ngac.js');
        const {random,samples}=await import('./network.js');
        const {evaluate}=await import('./surface.js');
        const field=decode(last.fit.bytes);
        const test=samples(random(167),()=>0,4096);
        const points=[...test];
        for (let x=-1;x<=1;x+=.25) for(let y=-1;y<=1;y+=.25)
            for(let z=-1;z<=1;z+=.25) points.push(x,y,z,0);
        return {file:btoa(String.fromCharCode(...last.fit.bytes)), points,
            values:[...evaluate(points,field)], ms:last.fit.encodeMs,
            score:last.fit.rms,span:last.shape.span};
    }""")
    assert base64.b64decode(data["file"]) == blob
    points = np.asarray(data["points"], np.float32).reshape(-1, 4)[:, :3].copy()
    values = np.array(data["values"], np.float32)
    assert len(values) == 4825 and np.isfinite(values).all()
    field = AdaptiveField(blob)
    python = field(torch.from_numpy(points)).numpy().ravel()
    cpp = cpp_values(program, path, points)
    differences = [float(np.max(abs(other - values))) for other in (python, cpp)]
    assert max(differences) <= TOLERANCE
    print(
        f"{path.name}: {len(blob)} B, {100 * data['score'] / data['span']:.7f}%, {data['ms']:.1f} ms encode, max |diff| Python/C++",
        *differences,
    )


def check_open(page, path):
    page.evaluate("window.saved=last.fit.model; window.last={}")
    drop(page, path.name, path.read_bytes())
    expect(page.locator("#status")).to_have_text("Opened", timeout=15000)
    expect(page.locator("#train")).to_be_hidden()
    expect(page.locator("#fit-error")).to_have_text(f"{path.stat().st_size:,} bytes")
    assert page.evaluate("""()=>!last.ready && !last.frame && !last.encode &&
        ['vertices','faces','values'].every(k=>{
            const a=saved[k], b=last.opened.model[k];
            return a.length===b.length && a.every((x,i)=>x===b[i]);
        })""")
    with page.expect_download() as stl:
        page.click("#export")
    out = path.with_suffix(".stl")
    stl.value.save_as(out)
    data = out.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    assert count > 0 and len(data) == 84 + 50 * count
    records = np.frombuffer(
        data,
        dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")],
        offset=84,
    )
    assert np.isfinite(records["vertices"]).all()
    np.testing.assert_allclose(np.linalg.norm(records["normal"], axis=1), 1, atol=1e-6)
    # Each edge must appear twice, in opposite directions. A fused pair of
    # strands used to produce four triangles on one edge of the knot.
    edges = Counter(
        (tuple(face[j]), tuple(face[(j + 1) % 3]))
        for face in records["vertices"]
        for j in range(3)
    )
    assert all(count == 1 and edges[b, a] == 1 for (a, b), count in edges.items())
    a, b, c = records["vertices"].transpose(1, 0, 2)
    assert np.sum(np.cross(a, b) * c) > 0
    if path.stem == "knot":
        drop(page, out.name, data)
        expect(page.locator("#status")).to_have_text("Ready · CPU", timeout=20000)


def damaged(blob):
    def checksum(raw):
        raw = bytearray(raw)
        struct.pack_into("<I", raw, 20, zlib.crc32(raw[:20] + raw[24:]))
        return bytes(raw)

    yield blob[:10], "truncated header"
    yield bytes(65537), "larger than"
    yield blob[:-1], "checksum"
    yield checksum(blob + b"x"), "length"
    yield checksum(blob[:1] + bytes(1) + blob[2:]), "header"
    yield checksum(blob[:4] + struct.pack("<f", np.nan) + blob[8:]), "scale"
    yield checksum(blob[:12] + b"\xff" * 4 + blob[16:]), "length"
    stream_size = struct.unpack_from("<I", blob, 16)[0]
    yield (
        checksum(blob[:16] + struct.pack("<I", stream_size + 2) + blob[20:] + bytes(2)),
        "stream ending",
    )
    # A compact zero field that exceeds the reader's density limit.
    dense = [
        (np.zeros((8**i, 56), np.int64), np.full(8**i, i < 3), np.zeros(8**i, np.int64))
        for i in range(4)
    ]
    yield encode(dense, 5, 0.01, 0), "coefficient limit"
    # Intact headers and checksums, but invalid flags or fine levels.
    for flag, fine, why in [(-1, 0, "split"), (0, 8, "precision")]:
        level = (np.zeros((1, 4), np.int64), np.array([flag]), np.array([fine]))
        yield encode([level], 1, 0.01, 0), why


def check_python_file(page):
    # Unlike browser output, use degree eight, nonzero growth and varying
    # precision. The polynomial x²+y²+z²-1/4 has a visible zero set.
    root = np.zeros((1, 165), np.int64)
    root[0, [0, 4, 6, 9]] = [1280, 512, 512, 512]
    children = np.zeros((8, 165), np.int64)
    children[:, 0] = np.arange(-4, 4)
    levels = [
        (root, np.array([True]), np.array([0])),
        (children, np.zeros(8, bool), np.arange(8)),
    ]
    data = encode(levels, 8, 2**-10, 1.5)
    drop(page, "sphere.ngac", data)
    expect(page.locator("#status")).to_have_text("Opened", timeout=15000)
    actual = page.evaluate("Array.from(last.opened.model.values)")
    axis = torch.linspace(-1, 1, 42, dtype=torch.float64).float()
    points = torch.cartesian_prod(axis, axis, axis).flip(1)
    values = AdaptiveField(data)(points).numpy().ravel()
    np.testing.assert_allclose(actual, values, rtol=0, atol=TOLERANCE)


def check_files(page, url):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        program = folder / ("sample.exe" if os.name == "nt" else "sample")
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O2",
                ROOT / "cpp/sample.cpp",
                "-o",
                program,
            ],
            check=True,
        )
        for name in ["Trefoil knot", "Links", "Spring", "Bloom", "Block", "mesh"]:
            if name == "mesh":
                drop(page, "tetrahedron.obj", MESH)
            elif name != "Trefoil knot":
                page.get_by_role("button", name=name, exact=True).click()
            path = save(page, folder)
            verify(page, program, path)
            check_open(page, path)
        for data, reason in damaged(path.read_bytes()):
            drop(page, "bad.ngac", data)
            expect(page.locator("#alert")).to_contain_text(reason)
            expect(page.locator("#export")).to_be_disabled()
        check_python_file(page)
        page.goto(url + "live/")
        expect(page.locator("#status")).to_have_text("Ready · CPU", timeout=15000)
