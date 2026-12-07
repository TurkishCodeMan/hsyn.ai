"""hsyn.ai kayıp yüzeyini Blender (Cycles) ile render eder.

Web görselleştiricisiyle aynı veri ve aynı işleme: log10 kayıp, Catmull-Rom 4x yumuşatma,
viridis renkler, log ölçekte eşit aralıklı kontur çizgileri, zemine inen kaide, turuncu eğitim yolu.

Çalıştırma (ikisinden biri):
  blender -b -P blender/render_landscape.py -- --phase base --out web/render.png
  python blender/render_landscape.py --phase base --out web/render.png      (pip install bpy ile)

Seçenekler: --data web/data/landscapes.json --res 2400 1000 --samples 128 --az -100 --el 32 --dist 4.4 --no-path
"""
import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

UP, WIDTH, ZH, FLOOR = 4, 2.5, 0.95, -0.16
VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"]


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--data", default=os.path.join(root, "web", "data", "landscapes.json"))
    ap.add_argument("--phase", default="base")
    ap.add_argument("--out", default=os.path.join(root, "web", "render.png"))
    ap.add_argument("--res", nargs=2, type=int, default=[2400, 1000])
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--az", type=float, default=-100)
    ap.add_argument("--el", type=float, default=32)
    ap.add_argument("--dist", type=float, default=4.4)
    ap.add_argument("--no-path", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="Cycles'ta CUDA/OptiX dene")
    return ap.parse_args(argv)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_lin(h, a=1.0):
    return tuple(srgb_to_linear(int(h[i:i + 2], 16) / 255) for i in (1, 3, 5)) + (a,)


def catmull(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (3 * p1 - p0 - 3 * p2 + p3) * t3)


def upsample(G):
    """Satırlar (yön 1) sonra sütunlar (yön 2) boyunca Catmull-Rom; web ile birebir aynı."""
    nB, nA = G.shape
    N, M = (nA - 1) * UP + 1, (nB - 1) * UP + 1
    R = np.zeros((nB, N))
    for q in range(N):
        u = q / UP; j = min(int(u), nA - 2); t = u - j
        R[:, q] = catmull(G[:, max(j - 1, 0)], G[:, j], G[:, j + 1], G[:, min(j + 2, nA - 1)], t)
    H = np.zeros((M, N))
    for p in range(M):
        v = p / UP; i = min(int(v), nB - 2); s = v - i
        H[p] = catmull(R[max(i - 1, 0)], R[i], R[i + 1], R[min(i + 2, nB - 1)], s)
    return H


def build_surface(d):
    G = np.log10(np.maximum(np.array(d["loss"], dtype=np.float64), 1e-6))
    lo, hi = G.min(), G.max()
    Hn = (np.clip(upsample(G), lo, hi) - lo) / max(hi - lo, 1e-9)
    M, N = Hn.shape
    A, B = np.array(d["a"]), np.array(d["b"])
    depth = WIDTH * float(np.clip((B[-1] - B[0]) / (A[-1] - A[0]), 0.55, 1.0))
    kx, ky = WIDTH / (A[-1] - A[0]), depth / (B[-1] - B[0])
    cx, cy = (A[0] + A[-1]) / 2, (B[0] + B[-1]) / 2
    xs = (np.linspace(A[0], A[-1], N) - cx) * kx
    ys = (np.linspace(B[0], B[-1], M) - cy) * ky

    verts, faces, hval, skirt = [], [], [], []
    for p in range(M):
        for q in range(N):
            verts.append((xs[q], ys[p], ZH * Hn[p, q])); hval.append(Hn[p, q]); skirt.append(0.0)
    for p in range(M - 1):
        for q in range(N - 1):
            a = p * N + q
            faces.append((a, a + 1, a + N + 1, a + N))
    # kaide: perimetre boyunca zemine inen duvarlar + alt yüz
    per = [(0, q) for q in range(N - 1)] + [(p, N - 1) for p in range(M - 1)] + \
          [(M - 1, q) for q in range(N - 1, 0, -1)] + [(p, 0) for p in range(M - 1, 0, -1)]
    # kaide köşeleri yüzeyle paylaşılmaz: ayrı üst kopya (skirt=1) kontur çizgisinin ve
    # yumuşak gölgelemenin duvara taşmasını önler
    n = len(per)
    top, bot = len(verts), len(verts) + n
    for (p, q) in per:
        verts.append((xs[q], ys[p], ZH * Hn[p, q])); hval.append(Hn[p, q]); skirt.append(1.0)
    for (p, q) in per:
        verts.append((xs[q], ys[p], FLOOR)); hval.append(Hn[p, q]); skirt.append(1.0)
    wall_faces = []
    for k in range(n):
        k1 = (k + 1) % n
        wall_faces.append((top + k, bot + k, bot + k1, top + k1))
    faces += wall_faces
    faces.append(tuple(bot + k for k in range(n))[::-1])

    me = bpy.data.meshes.new("landscape")
    me.from_pydata(verts, [], faces)
    me.update()
    n_surf = (M - 1) * (N - 1)
    for i, f in enumerate(me.polygons):
        f.use_smooth = i < n_surf          # yüzey yumuşak, duvarlar düz
    for name, vals in (("h", hval), ("skirt", skirt)):
        at = me.attributes.new(name, "FLOAT", "POINT")
        at.data.foreach_set("value", vals)
    ob = bpy.data.objects.new("landscape", me)
    bpy.context.collection.objects.link(ob)

    def h_at(x, y):
        fq = (x / kx + cx - A[0]) / (A[-1] - A[0]) * (N - 1)
        fp = (y / ky + cy - B[0]) / (B[-1] - B[0]) * (M - 1)
        q0, p0 = int(np.clip(np.floor(fq), 0, N - 2)), int(np.clip(np.floor(fp), 0, M - 2))
        tq, tp = np.clip(fq - q0, 0, 1), np.clip(fp - p0, 0, 1)
        return (Hn[p0, q0] * (1 - tq) + Hn[p0, q0 + 1] * tq) * (1 - tp) + (Hn[p0 + 1, q0] * (1 - tq) + Hn[p0 + 1, q0 + 1] * tq) * tp

    path = [((pt[0] - cx) * kx, (pt[1] - cy) * ky) for pt in d["path"]]
    path = [(x, y, ZH * h_at(x, y) + 0.012) for x, y in path]
    return ob, path


def surface_material():
    m = bpy.data.materials.new("viridis")
    m.use_nodes = True
    nt = m.node_tree; N_, L = nt.nodes, nt.links
    bsdf = N_["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.5
    h = N_.new("ShaderNodeAttribute"); h.attribute_name = "h"
    sk = N_.new("ShaderNodeAttribute"); sk.attribute_name = "skirt"
    ramp = N_.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].position, el[0].color = 0.0, hex_lin(VIRIDIS[0])
    el[1].position, el[1].color = 1.0, hex_lin(VIRIDIS[-1])
    for i, c in enumerate(VIRIDIS[1:-1], 1):
        e = el.new(i / 9); e.color = hex_lin(c)
    L.new(h.outputs["Fac"], ramp.inputs["Fac"])
    # kontur çizgisi: |fract(22 h) - 0.5| > 0.46
    mul = N_.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 22.0
    fr = N_.new("ShaderNodeMath"); fr.operation = "FRACT"
    sb = N_.new("ShaderNodeMath"); sb.operation = "SUBTRACT"; sb.inputs[1].default_value = 0.5
    ab = N_.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"
    mr = N_.new("ShaderNodeMapRange"); mr.inputs["From Min"].default_value = 0.455; mr.inputs["From Max"].default_value = 0.49
    mr.inputs["To Min"].default_value = 0.0; mr.inputs["To Max"].default_value = 0.42
    L.new(h.outputs["Fac"], mul.inputs[0]); L.new(mul.outputs[0], fr.inputs[0]); L.new(fr.outputs[0], sb.inputs[0])
    L.new(sb.outputs[0], ab.inputs[0]); L.new(ab.outputs[0], mr.inputs["Value"])
    nosk = N_.new("ShaderNodeMath"); nosk.operation = "SUBTRACT"; nosk.inputs[0].default_value = 1.0
    L.new(sk.outputs["Fac"], nosk.inputs[1])
    lineAmt = N_.new("ShaderNodeMath"); lineAmt.operation = "MULTIPLY"
    L.new(mr.outputs["Result"], lineAmt.inputs[0]); L.new(nosk.outputs[0], lineAmt.inputs[1])
    mixLine = N_.new("ShaderNodeMix"); mixLine.data_type = "RGBA"
    L.new(lineAmt.outputs[0], mixLine.inputs["Factor"]); L.new(ramp.outputs["Color"], mixLine.inputs["A"])
    mixLine.inputs["B"].default_value = (0.9, 0.92, 1.0, 1.0)
    # kaide: aynı renk, koyulaştırılmış
    dark = N_.new("ShaderNodeMix"); dark.data_type = "RGBA"; dark.blend_type = "MULTIPLY"
    dark.inputs["Factor"].default_value = 1.0; dark.inputs["B"].default_value = (0.06, 0.06, 0.07, 1)
    L.new(ramp.outputs["Color"], dark.inputs["A"])
    final = N_.new("ShaderNodeMix"); final.data_type = "RGBA"
    L.new(sk.outputs["Fac"], final.inputs["Factor"]); L.new(mixLine.outputs["Result"], final.inputs["A"]); L.new(dark.outputs["Result"], final.inputs["B"])
    L.new(final.outputs["Result"], bsdf.inputs["Base Color"])
    return m


def emit_material(name, rgb, strength):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = rgb + (1,)
    b.inputs["Emission Color"].default_value = rgb + (1,)
    b.inputs["Emission Strength"].default_value = strength
    return m


def add_path(path):
    cu = bpy.data.curves.new("path", "CURVE"); cu.dimensions = "3D"
    cu.bevel_depth = 0.0075; cu.bevel_resolution = 4
    sp = cu.splines.new("POLY"); sp.points.add(len(path) - 1)
    for p, (x, y, z) in zip(sp.points, path):
        p.co = (x, y, z, 1)
    ob = bpy.data.objects.new("path", cu); bpy.context.collection.objects.link(ob)
    orange = emit_material("orange", (1.0, 0.22, 0.05), 2.5)
    ob.data.materials.append(orange)
    white = emit_material("white", (1.0, 1.0, 1.0), 3.0)
    for i, (x, y, z) in enumerate(path):
        first, last = i == 0, i == len(path) - 1
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03 if (first or last) else 0.014, location=(x, y, z), segments=24, ring_count=12)
        s = bpy.context.active_object
        bpy.ops.object.shade_smooth()
        s.data.materials.append(white if first else orange)


def scene_setup(a):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = a.samples
    sc.cycles.use_denoising = True
    if a.gpu:
        try:
            pr = bpy.context.preferences.addons["cycles"].preferences
            pr.compute_device_type = "OPTIX"; pr.get_devices()
            for dv in pr.devices: dv.use = True
            sc.cycles.device = "GPU"
        except Exception as e:  # noqa
            print("GPU kullanılamadı, CPU ile devam:", e)
    sc.render.resolution_x, sc.render.resolution_y = a.res
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = "PNG"
    try:
        sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        sc.view_settings.view_transform = "Filmic"
    w = sc.world or bpy.data.worlds.new("w"); sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = hex_lin("#0b0e15"); bg.inputs["Strength"].default_value = 0.6

    # zemin
    bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 0, FLOOR - 0.001))
    fl = bpy.context.active_object
    fm = bpy.data.materials.new("floor"); fm.use_nodes = True
    fb = fm.node_tree.nodes["Principled BSDF"]
    fb.inputs["Base Color"].default_value = hex_lin("#0a0c12"); fb.inputs["Roughness"].default_value = 0.8
    fl.data.materials.append(fm)

    # ışıklar: sıcak ana ışık (sol üst), soğuk dolgu (karşı taraf), arkadan kenar ışığı
    def light(kind, loc, energy, color, size=1.0):
        ld = bpy.data.lights.new(kind, kind); ld.energy = energy; ld.color = color
        if kind == "AREA": ld.size = size
        if kind == "SUN": ld.angle = math.radians(6)
        lo = bpy.data.objects.new(kind, ld); bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (Vector((0, 0, ZH * 0.3)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    light("SUN", (-2.5, -3.2, 4.0), 2.6, (1.0, 0.93, 0.84))
    light("AREA", (3.5, 1.6, 2.2), 70, (0.75, 0.84, 1.0), size=2)
    light("AREA", (0.5, 4.0, 1.4), 45, (0.7, 0.8, 1.0), size=1.5)

    # kamera: web görünümüyle aynı açılar
    tgt = Vector((0, 0, ZH * 0.36))
    az, el = math.radians(a.az), math.radians(a.el)
    eye = tgt + a.dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cd = bpy.data.cameras.new("cam"); cd.sensor_fit = "VERTICAL"; cd.angle = math.radians(30)
    co = bpy.data.objects.new("cam", cd); bpy.context.collection.objects.link(co)
    co.location = eye
    co.rotation_euler = (tgt - eye).to_track_quat("-Z", "Y").to_euler()
    sc.camera = co


def main():
    a = args()
    data = json.load(open(a.data))
    if a.phase not in data:
        raise SystemExit(f"Faz bulunamadı: {a.phase}. Mevcut: {[k for k in data if not k.startswith('_')]}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ob, path = build_surface(data[a.phase])
    ob.data.materials.append(surface_material())
    if not a.no_path:
        add_path(path)
    scene_setup(a)
    bpy.context.scene.render.filepath = os.path.abspath(a.out)
    bpy.ops.render.render(write_still=True)
    print("Render yazıldı:", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
