"""Tests for mesh SDF utilities, pack/unpack CLI, and DCT3D codec round-trip."""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from neural_geometry import mesh_sdf
from neural_geometry.pack import NGF_HEADER, unwrap_ngf, wrap_ngf
from scripts.compare_codecs import decode_dct3d, encode_dct3d

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_icosphere(subdivisions: int = 2, radius: float = 1.0, center=(0.0, 0.0, 0.0)):
    """Generate a closed, outward-oriented icosphere triangle mesh."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=np.int32,
    )
    for _ in range(subdivisions):
        v_list = list(verts)
        cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key not in cache:
                m = 0.5 * (v_list[a] + v_list[b])
                m /= np.linalg.norm(m)
                cache[key] = len(v_list)
                v_list.append(m)
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab = midpoint(int(a), int(b))
            bc = midpoint(int(b), int(c))
            ca = midpoint(int(c), int(a))
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        verts = np.asarray(v_list, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)
    return verts * float(radius) + np.asarray(center, dtype=np.float64), faces


def write_ply_ascii(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(vertices)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\nend_header\n")
        for v in vertices:
            f.write(f"{v[0]} {v[1]} {v[2]}\n")
        for tri in faces:
            f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")


def write_ply_binary_be(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    header = (
        "ply\nformat binary_big_endian 1.0\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\n"
        "property uchar intensity\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(vertices, dtype=">f4").tobytes())
        for tri in faces:
            f.write(struct.pack(">BBiii", 128, 3, int(tri[0]), int(tri[1]), int(tri[2])))


def test_ply_and_obj_loaders_and_watertight_repair(tmp_path):
    verts, faces = make_icosphere(subdivisions=2, radius=2.5, center=(1.0, -2.0, 0.5))

    ply_ascii = tmp_path / "sphere_ascii.ply"
    ply_be = tmp_path / "sphere_be.ply"
    obj_path = tmp_path / "sphere.obj"
    write_ply_ascii(ply_ascii, verts, faces)
    write_ply_binary_be(ply_be, verts, faces)
    mesh_sdf.save_obj(obj_path, verts, faces)

    for p in (ply_ascii, ply_be, obj_path):
        v, f = mesh_sdf.load_mesh(p)
        assert v.shape == verts.shape
        assert f.shape == faces.shape
        np.testing.assert_allclose(v, verts, atol=1e-5)
        topo = mesh_sdf.check_watertight(v, f)
        assert topo["watertight"] is True
        assert topo["boundary_edges"] == 0

    # Punch a single-triangle hole and verify hole capping restores watertightness
    open_faces = faces[1:]
    assert mesh_sdf.check_watertight(verts, open_faces)["watertight"] is False
    assert mesh_sdf.check_watertight(verts, open_faces)["boundary_edges"] == 3
    rv, rf, rep = mesh_sdf.repair_holes(verts, open_faces)
    assert rep["holes_filled"] == 1
    assert mesh_sdf.check_watertight(rv, rf)["watertight"] is True


def test_exact_sdf_grid_matches_triangle_bvh_native_and_fallback(monkeypatch):
    verts, faces = make_icosphere(subdivisions=2, radius=0.65)
    grid_native = mesh_sdf.exact_sdf_grid(verts, faces, n=33)
    ver = mesh_sdf.verify_sdf_grid(verts, faces, grid_native, n_points=500, seed=7)
    assert ver["node_max"] < 1e-6
    assert ver["node_sign_mismatch"] == 0
    assert ver["tricubic"]["rms"] < 2e-3

    # Verify pure-Python fallback produces identical results
    monkeypatch.setattr(mesh_sdf, "_native_bvh", None)
    grid_py = mesh_sdf.exact_sdf_grid(verts, faces, n=33)
    np.testing.assert_allclose(grid_py, grid_native, atol=1e-6)


def test_pack_and_unpack_cli_roundtrip(tmp_path):
    center = np.array([3.0, -1.5, 2.0])
    radius = 2.5
    verts, faces = make_icosphere(subdivisions=2, radius=radius, center=center)
    mesh_in = tmp_path / "sphere.ply"
    ngf_out = tmp_path / "sphere.ngf"
    obj_out = tmp_path / "restored.obj"
    write_ply_ascii(mesh_in, verts, faces)

    budget = 8192
    p_pack = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "neural_geometry.pack",
            str(mesh_in),
            str(ngf_out),
            "--bytes",
            str(budget),
            "--grid",
            "49",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_pack.returncode == 0, p_pack.stderr
    assert ngf_out.exists()
    assert 0 < ngf_out.stat().st_size <= budget

    p_unpack = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "neural_geometry.unpack",
            str(ngf_out),
            str(obj_out),
            "--resolution",
            "65",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p_unpack.returncode == 0, p_unpack.stderr
    assert obj_out.exists()

    v_out, f_out = mesh_sdf.load_mesh(obj_out)
    assert len(v_out) > 100 and len(f_out) > 100
    # Restored vertices should lie on the sphere at original world center and radius
    radial_err = np.abs(np.linalg.norm(v_out - center[None, :], axis=1) - radius)
    assert float(radial_err.mean()) < 0.03
    assert float(np.percentile(radial_err, 95)) < 0.06


def test_ngf_header_rejects_tampering():
    fake_blob = bytes([0xAC, 5, 1, 0])
    wrapped = wrap_ngf(fake_blob, np.array([1.0, 2.0, 3.0]), 0.5)
    assert len(wrapped) == NGF_HEADER.size + len(fake_blob)
    blob, center, scale = unwrap_ngf(wrapped)
    assert blob == fake_blob
    np.testing.assert_allclose(center, [1.0, 2.0, 3.0])
    assert scale == pytest.approx(0.5)

    # Flip a byte in the NGF1 header -> checksum failure
    bad = bytearray(wrapped)
    bad[5] ^= 0xFF
    with pytest.raises(ValueError, match="checksum"):
        unwrap_ngf(bytes(bad))

    # Raw 0xAC blob still unwraps with identity transform
    blob_raw, center_raw, scale_raw = unwrap_ngf(fake_blob)
    assert blob_raw == fake_blob
    np.testing.assert_allclose(center_raw, [0.0, 0.0, 0.0])
    assert scale_raw == 1.0


def test_dct3d_zlib_roundtrip():
    rng = np.random.default_rng(0)
    axis = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    vol = (np.sqrt(x**2 + y**2 + z**2) - 0.5).astype(np.float32)
    blob = encode_dct3d(vol, bs=8, step=5e-3, backend="zlib", interp_order=3, level=6)
    dec, order = decode_dct3d(blob)
    assert order == 3
    assert dec.shape == vol.shape
    assert float(np.sqrt(np.mean((dec - vol) ** 2))) < 5e-3
    assert rng is not None
