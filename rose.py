"""
Python Lily Flower - an original procedural botanical renderer.

A bouquet of oriental lilies is grown entirely from mathematics:
parametric tepal surfaces, Catmull-Rom stem splines swept into tubes,
per-vertex colour ramps, a small Blinn-Phong style lighting model with
subsurface glow, and a painter's-algorithm rasteriser built on OpenCV.

Stages: stems/leaves -> wireframe blueprint -> pigmentation -> stamens
-> final reveal. 1080x1920, 30 fps, 13 seconds.
"""
import math, subprocess, sys, time
import numpy as np
import cv2

W, H, FPS, SECONDS = 1080, 1920, 30, 13.0
rng = np.random.default_rng(20261206)

# ---------------------------------------------------------------- utilities
def clamp01(x): return np.clip(x, 0.0, 1.0)
def ease(a, b, x):
    t = clamp01((x - a) / max(1e-6, b - a))
    return t * t * (3 - 2 * t)
def unit(v):
    v = np.asarray(v, np.float32)
    return v / max(1e-8, float(np.linalg.norm(v)))
def mix(a, b, t): return a * (1 - t) + b * t

# ---------------------------------------------------------------- backdrop
def backdrop():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W * 0.5, H * 0.44
    d = np.sqrt(((xx - cx) / (W * 0.72)) ** 2 + ((yy - cy) / (H * 0.52)) ** 2)
    glow = np.clip(1 - d, 0, 1) ** 2.2
    img = np.zeros((H, W, 3), np.float32)          # BGR
    img[..., 0] = 30 + 62 * glow                    # blue
    img[..., 1] = 4 + 12 * glow                     # green
    img[..., 2] = 22 + 40 * glow                    # red
    img = np.clip(img, 0, 255).astype(np.uint8)
    # soft glowing roses scattered behind the bouquet
    layer = np.zeros_like(img)
    spots = [(165, 350, 120, .4), (925, 560, 140, 1.8), (180, 1470, 130, 2.7),
             (910, 1620, 108, .9), (540, 215, 86, 3.3), (125, 930, 80, 1.1),
             (960, 1090, 88, 2.2)]
    for cxr, cyr, R, rot in spots:
        pts = []
        for th in np.linspace(0, 2 * math.pi, 160):
            rr = R * (0.86 + 0.13 * math.cos(5 * th + rot))
            pts.append([cxr + rr * math.cos(th), cyr + rr * math.sin(th)])
        cv2.polylines(layer, [np.array(pts, np.int32)], True, (165, 50, 205), 3, cv2.LINE_AA)
        pts = []                                    # spiral heart
        for th in np.linspace(0, 5.4 * math.pi, 240):
            rr = R * 0.60 * (th / (5.4 * math.pi)) ** 0.85 * (1 + 0.15 * math.sin(3 * th + rot))
            pts.append([cxr + rr * math.cos(th + rot), cyr + rr * math.sin(th + rot)])
        cv2.polylines(layer, [np.array(pts, np.int32)], False, (205, 80, 235), 3, cv2.LINE_AA)
    layer = cv2.GaussianBlur(layer, (0, 0), 7)
    return cv2.addWeighted(img, 1.0, layer, 0.42, 0)

BACKDROP = backdrop()
DUST = np.column_stack([rng.uniform(0, W, 170), rng.uniform(0, H, 170),
                        rng.uniform(14, 58, 170), rng.uniform(0, 6.28, 170),
                        rng.uniform(1.2, 3.4, 170)]).astype(np.float32)

# ---------------------------------------------------------------- surfaces
class Patch:
    """One parametric surface: grid of points, per-vertex RGB, timing."""
    __slots__ = ("pts", "rgb", "wire", "surf", "closed")
    def __init__(self, pts, rgb, wire, surf, closed=None):
        self.pts, self.rgb = pts, rgb
        self.wire, self.surf = wire, surf      # (t_start, t_end) windows
        self.closed = closed                    # bud pose to bloom from

def tepal(centre, axis, heading, length, half_w, variant, seed):
    """A single lily tepal as a parametric sheet P(u,v)."""
    NU, NV = 44, 24
    u = np.linspace(0, 1, NU, dtype=np.float32)[:, None]
    v = np.linspace(-1, 1, NV, dtype=np.float32)[None, :]
    side = unit(np.cross(axis, heading))
    # outline: narrow throat, broad shoulder, pointed tip
    outline = half_w * np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** 0.92), 0, 1) ** 1.18
    outline = outline * (1 + 0.05 * np.sin(u * 21 + seed) * np.abs(v) ** 2)      # edge ripple
    # centreline sweeps out and recurves backwards near the tip
    reach = length * (0.04 + 1.02 * u - 0.20 * u ** 3)
    rise = length * (0.13 * np.sin(u * math.pi * 0.72) - 0.30 * u ** 3.2)
    cup = length * (0.06 * v ** 2 * (1 - 0.55 * u)
                    + 0.045 * np.sin(v * 6.5 + seed) * u ** 3 * np.abs(v) ** 3)
    pts = (centre + heading * reach[..., None] + side * (v * outline)[..., None]
           + axis * (rise + cup)[..., None]).astype(np.float32)
    # colour ramp: magenta heart -> rose -> ivory margin
    palettes = {
        "stargazer": ((0.40, 0.08, 0.82), (0.70, 0.42, 0.98)),
        "soft":      ((0.48, 0.14, 0.86), (0.78, 0.52, 0.99)),
        "pale":      ((0.55, 0.24, 0.88), (0.85, 0.62, 1.00)),
    }
    deep, blush = [np.array(c, np.float32) for c in palettes[variant]]
    ivory = np.array([1.0, 0.98, 0.97], np.float32)
    nectar = np.array([0.55, 0.78, 0.25], np.float32)
    col = mix(deep, blush, clamp01(u * 1.55)[..., None])
    col = mix(col, ivory, clamp01((u - 0.30) / 0.70)[..., None] ** 1.25)
    col = mix(col, ivory, (np.abs(v) ** 2.2 * 0.78)[..., None])
    stripe = np.exp(-(v / 0.15) ** 2) * (1 - u)
    col = mix(col, ivory, (stripe * 0.35)[..., None])
    throat = np.exp(-(u / 0.16) ** 2) * np.exp(-(v / 0.5) ** 2)
    col = mix(col, nectar, (throat * 0.55)[..., None])
    col = col * (1 - 0.08 * (0.5 + 0.5 * np.sin(v * 22 + seed))[..., None] * (1 - u[..., None]))
    local = np.random.default_rng(seed)
    spots = (local.random((NU, NV)) > 0.93) & (u < 0.52) & (np.abs(v) > 0.14)
    col[spots] = col[spots] * 0.35 + np.array([0.16, 0.02, 0.34], np.float32) * 0.65
    return pts, col.astype(np.float32)

def leaf(origin, heading, length, half_w, seed):
    NU, NV = 26, 12
    u = np.linspace(0, 1, NU, dtype=np.float32)[:, None]
    v = np.linspace(-1, 1, NV, dtype=np.float32)[None, :]
    side = unit(np.cross(np.array([0, 0, 1], np.float32), heading))
    outline = half_w * np.clip(np.sin(np.pi * np.clip(u, 0, 1)), 0, 1) ** 0.85
    arch = 0.18 * np.sin(u * math.pi) - 0.30 * u ** 2
    fold = 0.10 * np.abs(v) * (1 - u)               # V-fold along midrib
    pts = (origin + heading * (u * length)[..., None]
           + side * (v * outline)[..., None]
           + np.array([0, 0, 1], np.float32) * (arch - fold)[..., None]).astype(np.float32)
    dark = np.array([0.02, 0.20, 0.15], np.float32)
    lite = np.array([0.10, 0.44, 0.30], np.float32)
    col = mix(dark, lite, u[..., None])
    col = col * (1 - 0.38 * np.abs(v)[..., None])
    midrib = np.exp(-(v / 0.08) ** 2)
    col = mix(col, np.array([0.55, 0.85, 0.45], np.float32), (midrib * 0.5)[..., None])
    return pts, col.astype(np.float32)

def stem_tube(control, radius):
    """Catmull-Rom spline through control points, swept as a tapered tube."""
    pts = []
    P = [control[0]] + list(control) + [control[-1]]
    for i in range(len(P) - 3):
        for s in np.linspace(0, 1, 14, endpoint=False, dtype=np.float32):
            s2, s3 = s * s, s * s * s
            pts.append(0.5 * ((2 * P[i+1]) + (-P[i] + P[i+2]) * s
                              + (2*P[i] - 5*P[i+1] + 4*P[i+2] - P[i+3]) * s2
                              + (-P[i] + 3*P[i+1] - 3*P[i+2] + P[i+3]) * s3))
    pts.append(control[-1])
    path = np.array(pts, np.float32)
    ring = 10
    ang = np.linspace(0, 2 * math.pi, ring, endpoint=False, dtype=np.float32)
    taper = np.linspace(1.0, 0.55, len(path), dtype=np.float32)[:, None]
    grid = (path[:, None, :]
            + np.stack([np.cos(ang), np.zeros(ring, np.float32), np.sin(ang)], -1)[None]
            * (radius * taper)[..., None]).astype(np.float32)
    base = np.array([0.05, 0.30, 0.18], np.float32)
    tip = np.array([0.16, 0.48, 0.28], np.float32)
    tt = np.linspace(0, 1, len(path), dtype=np.float32)[:, None]
    col = np.repeat(mix(base, tip, tt[..., None]), ring, axis=1)
    rings = 0.78 + 0.22 * np.sin(np.linspace(0, 46, len(path), dtype=np.float32))[:, None]
    col = col * (0.65 + 0.35 * np.cos(ang))[None, :, None] * rings[..., None]
    return grid, col.astype(np.float32), path

def filament(centre, axis, heading, length, seed):
    """Stamen: curved filament ribbon plus an anther patch."""
    s = np.linspace(0, 1, 16, dtype=np.float32)[:, None]
    curve = (centre + axis * (length * s ** 0.9)[..., None]
             + heading * (0.34 * length * s ** 2.2)[..., None]
             + np.array([0, -0.10, 0], np.float32) * (s ** 2)[..., None])
    side = unit(np.cross(axis, heading))
    grid = np.concatenate([curve - side * 0.012, curve + side * 0.012], axis=1)
    col = np.repeat(mix(np.array([0.6, 0.82, 0.4], np.float32),
                        np.array([1.0, 0.97, 0.95], np.float32), s[..., None]), 2, axis=1)
    tip = curve[-1, 0]
    NU, NV = 10, 8
    u = np.linspace(-1, 1, NU, dtype=np.float32)[:, None]
    v = np.linspace(-1, 1, NV, dtype=np.float32)[None, :]
    blob = (tip + heading * (u * 0.11)[..., None] + side * (v * 0.035 * np.sqrt(np.clip(1-u**2,0,1)))[..., None]
            + axis * (0.03 * (1 - u**2) * (1 - v**2))[..., None]).astype(np.float32)
    acol = np.repeat(mix(np.array([0.30, 0.06, 0.72], np.float32),
                         np.array([0.58, 0.28, 0.98], np.float32),
                         ((u + 1) / 2)[..., None]), NV, axis=1)
    return grid.astype(np.float32), col.astype(np.float32), blob, acol.astype(np.float32)


def rose_petal(centre, axis, heading, length, half_w, cup_amt, roll, seed):
    """One cupped rose petal: broad rounded blade, edges curling up,
    tip rolling back as it opens."""
    NU, NV = 30, 22
    u = np.linspace(0, 1, NU, dtype=np.float32)[:, None]
    v = np.linspace(-1, 1, NV, dtype=np.float32)[None, :]
    side = unit(np.cross(axis, heading))
    outline = half_w * np.clip(np.sin(np.pi * np.clip(0.12 + 0.88 * u, 0, 1) ** 0.9), 0, 1) ** 0.62
    reach = length * (0.05 + 0.95 * u)
    rise = length * (cup_amt * np.sin(u * math.pi * 0.62) - roll * np.clip(u - 0.62, 0, 1) ** 2 * 2.4)
    cup = length * (0.30 * v ** 2 * (0.35 + 0.65 * u)
                    + 0.05 * np.sin(v * 5.0 + seed) * u ** 3 * np.abs(v) ** 2)
    pts = (centre + heading * reach[..., None] + side * (v * outline)[..., None]
           + axis * (rise + cup)[..., None]).astype(np.float32)
    deep = np.array([0.42, 0.06, 0.72], np.float32)
    mid = np.array([0.72, 0.34, 0.96], np.float32)
    pale = np.array([0.97, 0.90, 1.00], np.float32)
    col = mix(deep, mid, clamp01(u * 1.4)[..., None])
    col = mix(col, pale, clamp01((u - 0.45) / 0.55)[..., None] ** 1.3)
    col = mix(col, pale, (np.abs(v) ** 2.4 * 0.55)[..., None])
    col = col * (1 - 0.16 * (0.5 + 0.5 * np.sin(v * 14 + seed))[..., None] * (1 - u[..., None]))
    return pts, col.astype(np.float32)

def rose_bloom(centre, scale, phase):
    """Layered rose: outer open petals, tighter inner whorls, spiral heart."""
    patches = []
    axis = unit(np.array([0.08 * math.sin(phase), 0.55, 0.83], np.float32))
    right = unit(np.cross(np.array([0, 1, 0], np.float32), axis))
    up = unit(np.cross(axis, right))
    layers = [(9, 1.18, 0.52, 0.10, 0.55, 0.00),   # count, len, width, cup, roll, lift
              (7, 0.92, 0.44, 0.30, 0.38, 0.10),
              (6, 0.66, 0.36, 0.55, 0.20, 0.20),
              (5, 0.44, 0.28, 0.85, 0.08, 0.30)]
    for li, (count, ln, wd, cup_amt, roll, lift) in enumerate(layers):
        for k in range(count):
            ang = phase + li * 0.55 + k * 2 * math.pi / count
            heading = right * math.cos(ang) + up * math.sin(ang)
            origin = centre + axis * (lift * scale)
            pts, col = rose_petal(origin, axis, heading, ln * scale, wd * scale,
                                  cup_amt, roll, int(phase * 50) + li * 13 + k)
            shade = 1.0 - li * 0.10
            patches.append(Patch(pts, (col * shade).astype(np.float32),
                                 (2.2, 4.4), (4.2, 7.4)))
    # spiral heart
    NU, NV = 22, 30
    u = np.linspace(0, 1, NU, dtype=np.float32)[:, None]
    th = np.linspace(0, 2 * math.pi, NV, dtype=np.float32)[None, :]
    profile = 0.20 * scale * np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** 0.8), 0, 1) ** 0.8
    swirl = 1 + 0.22 * np.cos(3 * th + u * 9.0 + phase)
    pts = (centre + axis * ((0.30 + 0.42 * u) * scale)[..., None]
           + (right * np.cos(th)[..., None] + up * np.sin(th)[..., None])
           * (profile * swirl)[..., None]).astype(np.float32)
    col = mix(np.array([0.46, 0.10, 0.78], np.float32),
              np.array([0.88, 0.62, 1.00], np.float32), u[..., None])
    patches.append(Patch(pts, np.repeat(col, NV, axis=1).astype(np.float32)
                         if col.shape[1] == 1 else col.astype(np.float32),
                         (2.4, 4.6), (4.4, 7.6)))
    return patches

# ---------------------------------------------------------------- bouquet
BLOOMS = [  # centre, scale, variant, phase
    (np.array([-0.42, 0.98, 0.10], np.float32), 0.92, "stargazer", 0.0),
    (np.array([0.84, 0.30, -0.12], np.float32), 0.78, "soft", 1.9),
    (np.array([-0.80, -0.40, 0.02], np.float32), 0.82, "pale", 3.4),
]
BUDS = [(np.array([0.30, 1.62, -0.18], np.float32), 0.70, 0.7),
        (np.array([1.02, 1.18, -0.28], np.float32), 0.58, 2.3)]

def build_bouquet():
    patches, filaments = [], []
    for bi, (centre, scale, variant, phase) in enumerate(BLOOMS):
        patches.extend(rose_bloom(centre, scale, phase))
    for centre, scale, phase in BUDS:
        # closed bud as a lobed lathe surface
        NU, NV = 30, 36
        u = np.linspace(0, 1, NU, dtype=np.float32)[:, None]
        th = np.linspace(0, 2 * math.pi, NV, dtype=np.float32)[None, :]
        profile = 0.30 * scale * np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** 0.78), 0, 1) ** 0.85
        lobes = 1 + 0.10 * np.cos(6 * th + phase) * np.sin(np.pi * u)
        axis = unit(np.array([0.14, 0.92, 0.38], np.float32))
        right = unit(np.cross(np.array([0, 1, 0], np.float32), axis))
        up = unit(np.cross(axis, right))
        pts = (centre + axis * (u * 1.25 * scale)[..., None]
               + (right * np.cos(th)[..., None] + up * np.sin(th)[..., None])
               * (profile * lobes)[..., None]).astype(np.float32)
        col = mix(np.array([0.32, 0.60, 0.26], np.float32),
                  np.array([0.62, 0.38, 0.96], np.float32),
                  clamp01(u * 1.5)[..., None])
        col = mix(col, np.array([1.0, 0.95, 0.96], np.float32),
                  clamp01((u - 0.72) / 0.28)[..., None] * 0.7)
        col = col * (0.82 + 0.18 * np.cos(6 * th + phase))[..., None]
        patches.append(Patch(pts, np.repeat(col, NV, axis=1).astype(np.float32)
                             if col.shape[1] == 1 else col.astype(np.float32),
                             (2.5, 4.8), (4.6, 7.6)))
    # stems + leaves
    tops = [b[0] + np.array([0, -0.18, -0.12], np.float32) for b in BLOOMS] + \
           [b[0] + np.array([0, -0.10, -0.06], np.float32) for b in BUDS]
    for si, top in enumerate(tops):
        base = np.array([top[0] * 0.55, -5.20, top[2] - 0.25], np.float32)
        mid1 = base * 0.62 + top * 0.38 + np.array([0.10 * math.sin(si * 2.1), 0, 0], np.float32)
        mid2 = base * 0.28 + top * 0.72 + np.array([-0.07 * math.cos(si * 1.7), 0, 0], np.float32)
        grid, col, path = stem_tube([base, mid1, mid2, top], 0.056)
        patches.append(Patch(grid, col, (0.0, 1.6), (0.8, 2.6)))
        for li, (frac, sgn, ls) in enumerate([(0.30, -1, 1.05), (0.52, 1, 0.9), (0.70, -1, 0.68)]):
            origin = path[int(frac * (len(path) - 1))]
            heading = unit(np.array([sgn * 1.0, 0.16, 0.38], np.float32))
            pts, col = leaf(origin, heading, 1.18 * ls, 0.135 * ls, si * 10 + li)
            patches.append(Patch(pts, col, (0.4, 2.0), (1.4, 3.4)))
    return patches, filaments

PATCHES, FILAMENTS = build_bouquet()

# ---------------------------------------------------------------- renderer
KEY = unit(np.array([-0.45, 0.65, 0.62], np.float32))
FILL = unit(np.array([0.62, -0.18, 0.76], np.float32))
RIM = unit(np.array([0.25, 0.45, -0.86], np.float32))

def camera(t):
    sway = 0.05 * math.sin(t * 0.55)
    rot_y = 0.16 * math.sin(t * 0.32) + 0.10 * ease(9.5, 13.0, t)
    cy, sy = math.cos(rot_y), math.sin(rot_y)
    R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    dist = 6.05 - 0.5 * ease(0, 13, t)
    target = np.array([sway, -0.08, 0], np.float32)
    return R, target, dist, 1490.0

def project(P, cam):
    R, target, dist, f = cam
    rel = (P - target) @ R.T
    z = np.maximum(dist - rel[..., 2], 0.4)
    sx = W * 0.5 + rel[..., 0] / z * f
    sy = H * 0.50 - rel[..., 1] / z * f
    return np.stack([sx, sy], -1), z, rel

def shade_patch(patch, cam, reveal):
    """Triangles for one patch: screen pts, BGR colours, mean depth."""
    P, C = patch.pts, patch.rgb
    # growth: scale surface out from its first row as it is revealed
    if reveal < 1.0:
        root = P[:1]
        P = root + (P - root) * (0.25 + 0.75 * reveal)
    scr, z, rel = project(P, cam)
    a, b, c, d = P[:-1, :-1], P[1:, :-1], P[:-1, 1:], P[1:, 1:]
    sa, sb, sc, sd = scr[:-1, :-1], scr[1:, :-1], scr[:-1, 1:], scr[1:, 1:]
    za, zb, zc, zd = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]
    ca, cb, cc, cd = C[:-1, :-1], C[1:, :-1], C[:-1, 1:], C[1:, 1:]
    tris = np.concatenate([np.stack([sa, sb, sc], 2).reshape(-1, 3, 2),
                           np.stack([sb, sd, sc], 2).reshape(-1, 3, 2)])
    world = np.concatenate([np.stack([a, b, c], 2).reshape(-1, 3, 3),
                            np.stack([b, d, c], 2).reshape(-1, 3, 3)])
    cols = np.concatenate([(ca + cb + cc) / 3, (cb + cd + cc) / 3]).reshape(-1, 3)
    depth = np.concatenate([(za + zb + zc) / 3, (zb + zd + zc) / 3]).reshape(-1)
    n = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    n[n[:, 2] < 0] *= -1
    diff = np.clip(n @ KEY, 0, 1)
    fill = np.clip(n @ FILL, 0, 1) * 0.35
    back = np.clip(-(n @ RIM), 0, 1) ** 2 * 0.55          # subsurface glow
    half = unit(KEY + np.array([0, 0, 1], np.float32))
    spec = np.clip(n @ half, 0, 1) ** 42 * 0.26
    green_dom = np.clip((cols[:, 1] - np.maximum(cols[:, 0], cols[:, 2])) * 4, 0, 1)
    neon = np.stack([cols[:, 0], cols[:, 1] * 0.60,
                     np.clip(cols[:, 2] + 0.40 * cols[:, 0], 0, 1)], 1)
    orange = ((cols[:, 0] > 0.65) & (cols[:, 1] > 0.18) & (cols[:, 1] < 0.72)
              & (cols[:, 2] < 0.32)).astype(np.float32)
    keep = np.maximum(green_dom, orange)
    cols = (neon * 0.0 + cols * 1.0) * (1 - keep[:, None]) + cols * keep[:, None]
    light = 0.34 + 0.66 * diff + fill
    rgb = cols * light[:, None] + cols * back[:, None] * np.array([1.0, 0.45, 0.75]) \
        + spec[:, None]
    bgr = np.clip(rgb[:, ::-1] * 255, 0, 255).astype(np.uint8)
    return tris, bgr, depth, scr

def render_frame(t):
    cam = camera(t)
    canvas = BACKDROP.copy()
    # drifting dust
    dust = np.zeros_like(canvas)
    for x, y, sp, ph, rad in DUST:
        yy = (y + sp * t) % H
        tw = 0.45 + 0.55 * math.sin(t * 2.4 + ph)
        cv2.circle(dust, (int(x + 14 * math.sin(t * 0.7 + ph)), int(yy)),
                   max(1, int(rad)), (int(235 * tw), int(170 * tw), int(250 * tw)), -1, cv2.LINE_AA)
    canvas = cv2.addWeighted(canvas, 1.0, cv2.GaussianBlur(dust, (0, 0), 3), 0.8, 0)
    canvas = cv2.addWeighted(canvas, 1.0, dust, 0.5, 0)

    draw = []          # (depth, screen tri, bgr)
    wire_layer = np.zeros_like(canvas)
    for patch in PATCHES:
        wire_t = ease(patch.wire[0], patch.wire[1], t)
        surf_t = ease(patch.surf[0], patch.surf[1], t)
        grow = max(wire_t, surf_t)
        if grow <= 0.01:
            continue
        tris, bgr, depth, scr = shade_patch(patch, cam, grow)
        if surf_t > 0.01:
            keep = depth > 0
            for tri, col, dep in zip(tris[keep], bgr[keep], depth[keep]):
                draw.append((dep, tri, col, surf_t))
        wire_a = wire_t * (1 - ease(patch.surf[0] + 0.6, patch.surf[1] + 0.8, t))
        if wire_a > 0.02:
            step_u = max(1, scr.shape[0] // 7); step_v = max(1, scr.shape[1] // 4)
            col = tuple(int(c * wire_a) for c in (190, 85, 215))
            for i in range(0, scr.shape[0], step_u):
                cv2.polylines(wire_layer, [scr[i].astype(np.int32)], False, col, 1, cv2.LINE_AA)
            for j in range(0, scr.shape[1], step_v):
                cv2.polylines(wire_layer, [scr[:, j].astype(np.int32)], False, col, 1, cv2.LINE_AA)
            nodes = scr[::step_u, ::step_v].reshape(-1, 2)
            for nx, ny in nodes:
                cv2.circle(wire_layer, (int(nx), int(ny)), 2,
                           tuple(int(c * wire_a) for c in (255, 235, 255)), -1, cv2.LINE_AA)
    # stamens appear in stage four
    stam_t = ease(7.6, 9.6, t)
    if stam_t > 0.01:
        for grid, col, blob, acol in FILAMENTS:
            for P, C in ((grid, col), (blob, acol)):
                fake = Patch(P, C, (0, 1), (0, 1))
                tris, bgr, depth, _ = shade_patch(fake, cam, stam_t)
                for tri, c, dep in zip(tris, bgr, depth):
                    draw.append((dep - 0.05, tri, c, stam_t))
    # painter's algorithm, far to near, with pigment fade-in
    draw.sort(key=lambda item: -item[0])
    solid = np.zeros_like(canvas)
    alpha = np.zeros((H, W), np.uint8)
    for dep, tri, col, a in draw:
        pts = tri.astype(np.int32)
        if pts[:, 0].max() < -40 or pts[:, 0].min() > W + 40 or \
           pts[:, 1].max() < -40 or pts[:, 1].min() > H + 40:
            continue
        cv2.fillPoly(solid, [pts], tuple(int(c) for c in col), cv2.LINE_AA)
        if a < 1.0:
            cv2.fillPoly(alpha, [pts], int(a * 255), cv2.LINE_AA)
        else:
            cv2.fillPoly(alpha, [pts], 255, cv2.LINE_AA)
    m = (alpha.astype(np.float32) / 255.0)[..., None]
    canvas = (canvas * (1 - m) + solid * m).astype(np.uint8)
    # wireframe glow over the top
    canvas = cv2.addWeighted(canvas, 1.0, cv2.GaussianBlur(wire_layer, (0, 0), 4), 0.40, 0)
    canvas = cv2.addWeighted(canvas, 1.0, wire_layer, 0.55, 0)
    # bloom / shine
    bright = np.maximum(canvas.astype(np.float32) - 192, 0).astype(np.uint8)
    canvas = cv2.addWeighted(canvas, 1.0, cv2.GaussianBlur(bright, (0, 0), 20), 0.62, 0)
    # vignette
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W/2) / (W * 0.78)) ** 2 + ((yy - H/2) / (H * 0.62)) ** 2)
    vig = np.clip(1.12 - 0.55 * d ** 2, 0.45, 1.0)
    return np.clip(canvas * vig[..., None], 0, 255).astype(np.uint8)

def main():
    if len(sys.argv) > 2 and sys.argv[1] == "still":
        cv2.imwrite(sys.argv[3], render_frame(float(sys.argv[2])))
        print("saved", sys.argv[3]); return
    out = sys.argv[1] if len(sys.argv) > 1 else "lily_animation.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
         "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    total = int(FPS * SECONDS); t0 = time.time()
    for i in range(total):
        proc.stdin.write(render_frame(i / FPS).tobytes())
        if i % 60 == 0:
            print(f"[{i}/{total}] {time.time()-t0:.0f}s", flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out, f"{time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
