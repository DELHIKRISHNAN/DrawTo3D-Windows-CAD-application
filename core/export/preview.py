"""Static shaded preview of a solid (PNG), with an optional quarter cut-away.

Used for reports and documentation; the interactive 3D viewer is separate.
"""

from __future__ import annotations

from pathlib import Path

import cadquery as cq
import numpy as np


def render_png(
    shape: cq.Shape,
    path: str | Path,
    cutaway: bool = True,
    title: str = "",
    size_px: tuple[int, int] = (1200, 900),
    elev: float = 24,
    azim: float = -58,
    dark: bool = False,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    bb = shape.BoundingBox()
    if cutaway:
        big = 2 * max(bb.xlen, bb.ylen, bb.zlen) + 10
        box = cq.Solid.makeBox(big, big, big, cq.Vector(bb.center.x, bb.center.y - big, bb.zmin - big / 4))
        shape = shape.cut(box)
    body = (0.62, 0.68, 0.76)
    cutc = (0.93, 0.55, 0.25)
    tris, cols = [], []
    light = np.array([-0.4, -0.6, 0.7])
    light /= np.linalg.norm(light)
    for face in shape.Faces():
        is_cut = False
        if cutaway and face.geomType() == "PLANE":
            n = face.normalAt().toTuple()
            c = face.Center()
            on_x = abs(n[0]) > 0.999 and abs(c.x - bb.center.x) < 1e-6
            on_y = abs(n[1]) > 0.999 and abs(c.y - bb.center.y) < 1e-6
            is_cut = on_x or on_y
        v, t = face.tessellate(0.02, 0.1)
        if not t:
            continue
        P = np.array([p.toTuple() for p in v])
        for a, b, c in t:
            tri = P[[a, b, c]]
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            k = 0.35 + 0.65 * abs(float(n / nn @ light))
            base = cutc if is_cut else body
            tris.append(tri)
            cols.append((base[0] * k, base[1] * k, base[2] * k, 1.0))

    bg = "#1f2329" if dark else "white"
    fig = plt.figure(figsize=(size_px[0] / 100, size_px[1] / 100), dpi=100, facecolor=bg)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg)
    ax.add_collection3d(Poly3DCollection(tris, facecolors=cols, edgecolors=cols, linewidths=0.3))
    obb = (bb.xmin, bb.xmax), (bb.ymin, bb.ymax), (bb.zmin, bb.zmax)
    half = max(b - a for a, b in obb) / 2
    for setter, (a, b) in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), obb, strict=True):
        m = (a + b) / 2
        setter(m - half, m + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, color="white" if dark else "black", fontsize=13)
    fig.subplots_adjust(0, 0, 1, 0.95 if title else 1)
    path = Path(path)
    fig.savefig(path, facecolor=bg)
    plt.close(fig)
    return path
