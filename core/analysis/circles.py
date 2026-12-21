"""Full circles of a scanned round view, also when dimension lines and worn ink broke them into many short pieces.

Every short piece points with its normal at the centre of its circle: where many normals meet there is a centre, and
the distances of the pieces from it give the radii.
"""

from __future__ import annotations

import numpy as np

from core.models.drawing import Page

CELL = 0.5


def find_circles(
    page: Page, least: float = 4.0, most: float = 80.0, cover: float = 0.62
) -> list[tuple[float, float, list[float]]]:
    """[(x, y, radii from large to small)] in sheet mm; a radius counts when ``cover`` of its circle is drawn."""
    mid, along = _pieces(page)
    if len(mid) < 30:
        return []
    nx, ny = int(page.width_mm / CELL) + 1, int(page.height_mm / CELL) + 1
    votes = np.zeros(nx * ny)
    normal = np.c_[-along[:, 1], along[:, 0]]
    for r in np.arange(least, most, CELL):
        for s in (-1, 1):
            c = ((mid + s * r * normal) / CELL).round().astype(int)
            ok = (c[:, 0] >= 0) & (c[:, 0] < nx) & (c[:, 1] >= 0) & (c[:, 1] < ny)
            votes += np.bincount(c[ok, 0] * ny + c[ok, 1], minlength=nx * ny)
    grid = votes.reshape(nx, ny)
    out = []
    for _ in range(40):
        i, j = np.unravel_index(int(grid.argmax()), grid.shape)
        if grid[i, j] < 20:
            break
        grid[max(i - 4, 0) : i + 5, max(j - 4, 0) : j + 5] = 0
        got = _radii(mid, along, np.array([i, j]) * CELL, least, most, cover)
        if got and not any(abs(got[0] - o[0]) < 0.5 and abs(got[1] - o[1]) < 0.5 for o in out):
            out.append(got)
    return out


def _pieces(page: Page, step: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Middle and direction of pieces about ``step`` long; long straight lines are left out."""
    mid, along = [], []
    for s in page.segments:
        p = np.asarray(s.points, float)
        d = np.diff(p, axis=0)
        n = np.hypot(d[:, 0], d[:, 1])
        for a, v, size in zip(p[:-1], d, n, strict=True):
            if size < 0.15 or size > 12:
                continue
            k = max(int(size / step), 1)
            t = (np.arange(k) + 0.5) / k
            mid.append(a + t[:, None] * v)
            along.append(np.repeat([v / size], k, axis=0))
    return (np.vstack(mid), np.vstack(along)) if mid else (np.empty((0, 2)), np.empty((0, 2)))


def _radii(mid, along, c, least, most, cover):
    radii: list[float] = []
    for turn in range(3):  # the first centre is only as good as the grid
        v = mid - c
        r = np.hypot(v[:, 0], v[:, 1])
        ok = (r > least) & (r < most) & (np.abs((v * along).sum(axis=1)) < 0.2 * r)
        reach = (0.6, 0.35, 0.25)[turn]
        v, r = v[ok], r[ok]
        if len(r) < 20:
            return None
        part = (np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360 // 10).astype(int)
        found = []
        for q in np.arange(r.min(), r.max() + 0.1, 0.1):
            near = np.abs(r - q) < reach
            share = len(set(part[near])) / 36
            if share >= (cover if turn else 0.8 * cover):
                found.append((share + 0.002 * near.sum(), q))
        if not found:
            return None
        radii = []
        for _, q in sorted(found, reverse=True):
            if all(abs(q - o) > 2 * reach for o in radii):
                radii.append(q)
        # centre and radii together, from all their pieces
        rows, rhs = [], []
        for k, q in enumerate(radii):
            near = np.abs(r - q) < reach
            u = v[near] / r[near, None]
            one = np.zeros((near.sum(), len(radii)))
            one[:, k] = 1
            rows.append(np.c_[u, one])
            rhs.append(r[near])
        x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        c, radii = c + x[:2], list(x[2:])
    return float(c[0]), float(c[1]), sorted((float(q) for q in radii), reverse=True)
