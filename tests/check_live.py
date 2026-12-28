"""Run with python -m tests.check_live, from the repository root."""

import base64
import functools
import os
import struct
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from playwright.sync_api import expect, sync_playwright

from neural_geometry.adaptive_chebyshev import (
    KINKED,
    AdaptiveField,
    Tree,
    decode,
    restriction,
)
from neural_geometry.models import Field
from tests.check_ngac import check_files

ROOT = Path(__file__).resolve().parents[1]
N = 124


def network(weights):
    model = Field(width=N, depth=2)
    a, b, c = model.net
    with torch.no_grad():
        a.linear.weight.copy_(weights[: 4 * N].reshape(N, 4)[:, :3])
        a.linear.bias.copy_(weights[3 : 4 * N : 4])
        b.linear.weight.copy_(weights[4 * N : -2 * N - 1].reshape(N, N))
        b.linear.bias.copy_(weights[-2 * N - 1 : -N - 1])
        c.weight.copy_(weights[-N - 1 : -1])
        c.bias.copy_(weights[-1:])
    return model


def check_steps(page):
    report = page.evaluate("""async () => {
        const {cpu,initial,samples,random}=await import('./network.js');
        const {gpu}=await import('./gpu.js');
        const {formulas}=await import('./shapes.js');
        const adapter=await navigator.gpu?.requestAdapter({forceFallbackAdapter:true});
        if (!adapter) throw Error('Software WebGPU required for the parity check');
        const net=await cpu(await (await fetch('network.wasm')).arrayBuffer());
        const weights=initial(), train=await gpu(weights,adapter);
        const rand=random(7654), sdf=formulas.Knot(), test=samples(random(167),sdf,256);
        const data=samples(rand,sdf,128);
        net.train(data,0);
        const result={initial:[...weights],data:[...data],grad:[...net.gradient],dw:0,dy:0};
        for (let i=1;i<=4;i++) {
            const batch=i===1 ? data : samples(rand,sdf,128);
            net.train(batch,i);
            await train(batch,i);
            const w=net.weights.slice(), y=net.predict(test);
            net.weights.set(weights);
            const z=net.predict(test);
            net.weights.set(w);
            result.dw=Math.max(result.dw,...weights.map((v,k)=>Math.abs(v-w[k])));
            result.dy=Math.max(result.dy,...y.map((v,k)=>Math.abs(v-z[k])));
        }
        // The worker submits several updates at once using dynamic offsets.
        const grouped=initial();
        const run=await gpu(grouped,await navigator.gpu.requestAdapter({forceFallbackAdapter:true}));
        await run(samples(random(7654),sdf,4*128),1);
        result.grouped=Math.max(...weights.map((v,k)=>Math.abs(v-grouped[k])));
        return result;
    }""")
    model = network(torch.tensor(report["initial"]))
    batch = torch.tensor(report["data"]).reshape(-1, 4)
    (model(batch[:, :3]).flatten() - batch[:, 3]).square().mean().backward()
    a, b, c = model.net
    grad = torch.cat(
        [
            torch.cat(
                [a.linear.weight.grad, a.linear.bias.grad[:, None]], dim=1
            ).flatten(),
            b.linear.weight.grad.flatten(),
            b.linear.bias.grad,
            c.weight.grad.flatten(),
            c.bias.grad,
        ]
    ).numpy()
    print("gradient max", np.max(np.abs(grad - report["grad"])))
    np.testing.assert_allclose(report["grad"], grad, atol=2e-6, rtol=0)
    print(
        "software WebGPU vs CPU, max weight and prediction", report["dw"], report["dy"]
    )
    assert report["dw"] < 5e-5 and report["dy"] < 1e-4
    assert report["grouped"] < 1e-6


def knot(points):
    """Independent double-precision tube distances on each of 192 segments."""
    t = np.linspace(0, 2 * np.pi, 193)
    curve = np.column_stack(
        [
            0.238 * (np.sin(t) + 2 * np.sin(2 * t)),
            0.238 * (np.cos(t) - 2 * np.cos(2 * t)) + 0.09,
            -0.22 * np.sin(3 * t),
        ]
    )
    diff = np.diff(curve, axis=0)
    length = np.sum(diff**2, axis=1)
    result = []
    for chunk in np.array_split(
        points.numpy().astype(float), (len(points) + 2047) // 2048
    ):
        a, b, c = [chunk[:, i, None] - curve[:-1, i] for i in range(3)]
        dx, dy, dz = diff.T
        u = np.clip((a * dx + b * dy + c * dz) / length, 0, 1)
        d2 = (a - dx * u) ** 2 + (b - dy * u) ** 2 + (c - dz * u) ** 2
        result.append(np.sqrt(d2.min(axis=1)) - 0.16)
    return torch.tensor(np.concatenate(result), dtype=torch.float32)


def adaptive(blob, points):
    """Decode independently and compare every leaf to the Python fitter."""
    levels, degree, step, growth = decode(blob)
    assert degree == 5 and growth == 0
    tree = Tree(knot, KINKED)
    predicted = np.zeros((1, 56))
    leaves = 0
    max_miss = 0
    for depth, (values, split, fine) in enumerate(levels):
        exact = tree.levels[depth]["exact"]
        unit = step * 2.0 ** (-fine[:, None])
        # Rebuild each predictor from its parent, independently of the page.
        expected = np.floor((exact - predicted) / unit + 0.5).astype(np.int64)
        np.testing.assert_array_equal(values, expected)
        built = predicted + values * unit
        miss = np.abs(exact - built)
        assert (miss <= 0.5001 * unit + 1e-10).all()
        max_miss = max(max_miss, miss.max())
        leaves += int((~split).sum())
        if split.any():
            tree.children(depth, np.flatnonzero(split))
            predicted = np.einsum(
                "ni,kij->nkj", built[split], restriction(degree)
            ).reshape(-1, 56)
    print("Chebyshev leaves vs Tree", leaves, "max coefficient error", max_miss)
    assert leaves == 2647
    return (
        AdaptiveField(blob)(torch.as_tensor(points, dtype=torch.float32))
        .numpy()
        .ravel()
    )


def check_scores(page):
    data = page.evaluate("""async () => {
        const {samples,random}=await import('./network.js');
        const {formulas}=await import('./shapes.js');
        const test=samples(random(167),formulas.Knot(),4096);
        const encode=bytes=>btoa(String.fromCharCode(...bytes));
        return {test:[...test], net:encode(last.frame.bytes), fit:encode(last.fit.bytes),
                rms:[last.frame.rms,last.fit.rms]};
    }""")
    net, fit = [base64.b64decode(data[k]) for k in ("net", "fit")]
    assert net[:8] == b"SINE\x01|\x02\x1e"
    assert len(net) == 64492 and 0 < len(fit) <= 65536
    points = torch.tensor(data["test"]).reshape(-1, 4)
    truth = knot(points[:, :3]).numpy()
    np.testing.assert_allclose(points[:, 3], truth, rtol=0, atol=1e-7)
    nn = network(torch.from_numpy(np.frombuffer(net, "<f4", offset=8).copy()))
    predictions = nn(points[:, :3]).detach().numpy().ravel()
    poly = adaptive(fit, points[:, :3].numpy().astype(float))
    rms = [np.sqrt(np.mean((pred - truth) ** 2)) for pred in (predictions, poly)]
    print("encoded bytes", len(net), len(fit), "independent RMS", *rms)
    np.testing.assert_allclose(rms, data["rms"], atol=1e-6, rtol=0)
    t = np.linspace(0, 2 * np.pi, 193)
    span = np.ptp(0.238 * (np.sin(t) + 2 * np.sin(2 * t))) + 0.32
    assert abs(page.evaluate("last.shape.span") - span) < 1e-10
    page.click("#about")
    expect(page.locator("dialog")).to_be_visible()
    for key, score, size in zip(["nn", "fit"], rms, [len(net), len(fit)]):
        expect(page.locator(f"#{key}-error")).to_have_text(
            f"{100 * score / span:.2f}% error"
        )
        expect(page.locator(f"#{key}-size")).to_have_text(f"{size / 1024:.0f} KiB")
        expect(page.locator("#numbers")).to_contain_text(f"{score:.6f} units")
        expect(page.locator("#bytes")).to_contain_text(f"{size:,} bytes")
    page.keyboard.press("Escape")
    expect(page.locator("dialog")).to_be_hidden()


def check_normals(page):
    """An analytic tube has no corrugation along its length."""
    error = page.evaluate("""async () => {
        const {surface,lattice,evaluate}=await import('./surface.js');
        const field=(x,y,z)=>Math.hypot(x-.33*y,z)-.16;
        const {vertices:v}=surface(42,evaluate(lattice(42),field));
        let worst=0, count=0;
        for(let i=0;i<v.length;i+=7){
            const [x,y,z,nx,ny,nz]=v.subarray(i,i+6);
            if(Math.abs(y)>.5) continue;
            const a=x-.33*y, b=-.33*a;
            const dot=(nx*a+ny*b+nz*z)/Math.hypot(nx,ny,nz)/Math.hypot(a,b,z);
            worst=Math.max(worst,Math.acos(Math.min(1,dot))*180/Math.PI);
            count++;
        }
        return count>100 ? worst : null;
    }""")
    print("Maximum tube normal error in degrees", error)
    assert error is not None and error < 0.5


def check_device_loss(page, url):
    # Intercept only this disposable test worker. Use the real device's
    # destroy method and keep the page and optimizer code unchanged.
    setup = """
        const request = navigator.gpu.requestAdapter.bind(navigator.gpu);
        navigator.gpu.requestAdapter = () => request({forceFallbackAdapter:true});
        const create = GPUAdapter.prototype.requestDevice;
        let device;
        GPUAdapter.prototype.requestDevice = async function(...args) {
            if (!this.info.isFallbackAdapter) throw Error('Expected a software adapter');
            device = await create.apply(this,args);
            return device;
        };
        const send = self.postMessage.bind(self);
        self.postMessage = (data,...args) => {
            send(data,...args);
            if (data.type === 'frame' && data.step === 384) device.destroy();
        };
    """

    def instrument(route):
        response = route.fetch()
        route.fulfill(response=response, body=setup + response.text())

    page.route("**/worker.js", instrument)
    page.goto(url + "live/?gpu=1")
    status = page.locator("#status")
    expect(status).to_have_text("Ready", timeout=15000)
    assert page.evaluate("last.ready.backend") == "WebGPU"
    page.click("#train")
    expect(status).to_have_text("Complete · CPU", timeout=180000)
    expect(page.locator("#alert")).to_contain_text("Continuing on CPU")
    assert page.evaluate("last.frame.step===768 && Number.isFinite(last.frame.rms)")
    print(
        "Software device loss at step 384, final RMS", page.evaluate("last.frame.rms")
    )


def check_ui(page, url):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script("""window.last={};
        window.Worker=class extends Worker {
            constructor(...args) {
                super(...args);
                this.addEventListener('message',({data})=>window.last[data.type]=data);
            }
        };""")
    page.goto(url + "live/")
    status = page.locator("#status")
    expect(status).to_have_text("Ready · CPU", timeout=15000)
    expect(page.locator("#alert")).to_be_hidden()
    check_files(page, url)
    check_normals(page)
    check_steps(page)
    assert (
        page.evaluate(
            "Array.from(document.querySelectorAll('#choices img')).filter(img=>img.naturalWidth>0).length"
        )
        == 5
    )
    page.locator("#train").press("Enter")
    expect(page.locator("#scrub")).to_be_enabled()
    pause = page.locator("#train")
    background = pause.evaluate("el => getComputedStyle(el).backgroundColor")
    pause.hover()
    expect(pause).to_have_css("background-color", background)
    page.click("#train")
    expect(status).to_contain_text("Paused")
    page.click("#restart")
    expect(status).to_contain_text("Training", timeout=15000)
    expect(status).to_contain_text("Complete", timeout=120000)
    expect(page.locator("main")).to_have_attribute("data-resolution", "128")
    assert page.evaluate("""() => {
        const {original,refined,detail}=last;
        return [original,refined,detail].every(d=>d.model.n===128 && d.model.faces.length>0)
            && original.model.vertices.length===7*refined.heat.length
            && original.heat.length===refined.heat.length;
    }""")
    check_scores(page)
    page.click("#replay")
    expect(status).to_contain_text("Replay")
    page.locator("#scrub").press("Home")
    expect(page.locator("main")).to_have_attribute("data-resolution", "42")
    page.locator("#scrub").press("End")
    expect(page.locator("main")).to_have_attribute("data-resolution", "128")
    page.locator("#scrub").press("Home")
    page.locator("#scrub").press("ArrowRight")
    expect(page.locator("#steps")).to_have_text("Step 2 / 768")
    page.locator("#view").press("ArrowRight")
    page.click("#errors")
    expect(page.locator("#legend")).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth === 390")
    github = page.locator("nav").get_by_role("link", name="GitHub")
    expect(github).to_be_in_viewport(ratio=1)
    expect(github).to_have_attribute("href", "https://github.com/Kxnar/neural-geometry")
    assert page.locator("#train").bounding_box()["y"] < 800
    expect(page.locator("#rotate")).to_have_text("Rotate")
    page.locator("#rotate").press("Enter")
    expect(page.locator("#rotate")).to_have_attribute("aria-pressed", "true")
    page.locator("#view").press("Home")
    expect(page.locator("#rotate")).to_have_attribute("aria-pressed", "false")
    page.locator("#errors").press("Space")
    expect(page.locator("#legend")).to_be_hidden()
    for name in ["Spring", "Links", "Bloom", "Block"]:
        page.get_by_role("button", name=name, exact=True).click()
        expect(status).to_contain_text("Ready", timeout=15000)
        expect(page.locator("#alert")).to_be_hidden()
        span = page.evaluate("last.shape.span")
        if name == "Bloom":
            assert 1.45 < span < 1.52
        else:
            np.testing.assert_allclose(
                span, {"Spring": 1.518, "Links": 1.5, "Block": 1.148}[name], atol=1e-7
            )
    obj = b"v 0 0 0\nv 0 0 1\nv 0 1 0\nv 1 0 0\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 4 3 2\n"

    def upload(name, data):
        page.set_input_files(
            "#file",
            {"name": name, "mimeType": "application/octet-stream", "buffer": data},
        )

    for name, data, error in [
        ("bad.obj", b"f 0 0 0", "Broken"),
        ("open.obj", obj[:-8], "Open"),
        ("big.stl", bytes(4194305), "too large"),
    ]:
        upload(name, data)
        expect(page.locator("#alert")).to_contain_text(error)
    # Check the signed field itself in addition to the file controls.
    tetra = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)]
    triangles = [(0, 1, 2), (0, 3, 1), (0, 2, 3), (3, 2, 1)]
    stl = (
        bytes(80)
        + struct.pack("<I", 4)
        + b"".join(
            struct.pack("<12fH", 0, 0, 0, *tetra[i], *tetra[j], *tetra[k], 0)
            for i, j, k in triangles
        )
    )
    ascii_stl = (
        "solid tetra\n"
        + "".join(
            "facet normal 0 0 0\nouter loop\n"
            + "".join(
                f"vertex {tetra[i][0]} {tetra[i][1]} {tetra[i][2]}\n" for i in face
            )
            + "endloop\nendfacet\n"
            for face in triangles
        )
        + "endsolid tetra"
    )
    for name, raw in (
        ("tetra.stl", stl),
        ("tetra.stl", ascii_stl.encode()),
        ("tetra.obj", obj),
    ):
        inside, outside = page.evaluate(
            """async ([name,data])=>{
            const {mesh}=await import('./shapes.js');
            const sdf=mesh(name,new Uint8Array(data).buffer);
            return [sdf(-.5,-.5,-.5),sdf(.3,.3,.3)];
        }""",
            [name, list(raw)],
        )
        assert inside < 0 < outside
    upload("tetra.obj", obj)
    expect(status).to_contain_text("Ready", timeout=15000)
    expect(page.locator("#source")).to_have_text("Local mesh")
    assert page.evaluate("last.shape.span") == 1.46
    page.goto(url + "#crossing")
    expect(page.locator("#crossing")).to_be_visible()
    page.get_by_role("button", name="Two spheres").click()
    expect(page.locator("h1")).to_contain_text("spheres")
    page.get_by_role("button", name="Narrow gap").click()
    expect(page.locator(".lead")).to_contain_text("150,000")
    page.get_by_role("button", name="Two plates").click()
    expect(page.locator(".lead")).to_contain_text("0.0033")
    check_device_loss(page, url)
    assert not errors, errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=ROOT / "demo")
    with (
        ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        sync_playwright() as p,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("DISPLAY", "WAYLAND_DISPLAY")
        }
        browser = p.chromium.launch(
            headless=True,
            env=env,
            args=[
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--enable-unsafe-webgpu",
            ],
        )
        page = browser.new_page(
            viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
        )
        check_ui(page, f"http://127.0.0.1:{server.server_port}/")
        browser.close()
        server.shutdown()
    print("Live demo checks passed")
