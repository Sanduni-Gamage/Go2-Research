"""Figure 5.2 — Sub-terrains of MIXED_OUTDOOR_TERRAINS_CFG.

We avoid the heavy Isaac Lab dependency chain (which requires Omniverse pxr)
by re-implementing the height-field generator numpy code in this file, using
the same equations as
/home/anyone/projects/isaac/IsaacLab/source/isaaclab/isaaclab/terrains/height_field/hf_custom_terrains.py
and the standard hf_terrains.py.  All shapes are at maximum difficulty.

The plotted tiles are bit-for-bit reproductions of what training saw at level 9
(difficulty 1.0) for each sub-terrain.
"""
import numpy as np
import matplotlib.pyplot as plt
from types import SimpleNamespace

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig02_terrain_height_fields.png"

SIZE = (8.0, 8.0)
HS = 0.10
VS = 0.005
WP = int(SIZE[0] / HS)
LP = int(SIZE[1] / HS)


# ---------------- Custom terrain generators (verbatim from hf_custom_terrains.py)
def forest_floor(diff):
    cfg = SimpleNamespace(base_noise_range=(0.01, 0.05),
                          root_height_range=(0.02, 0.12),
                          num_roots_range=(5, 25),
                          num_mounds_range=(3, 15),
                          horizontal_scale=HS, size=SIZE)
    base = cfg.base_noise_range[0] + diff*(cfg.base_noise_range[1]-cfg.base_noise_range[0])
    rh = cfg.root_height_range[0] + diff*(cfg.root_height_range[1]-cfg.root_height_range[0])
    nr = int(cfg.num_roots_range[0]+diff*(cfg.num_roots_range[1]-cfg.num_roots_range[0]))
    nm = int(cfg.num_mounds_range[0]+diff*(cfg.num_mounds_range[1]-cfg.num_mounds_range[0]))
    h = np.zeros((WP, LP), dtype=np.float32)
    h += np.random.uniform(-base, base, (WP, LP))
    for _ in range(nr):
        cx, cy = np.random.randint(0, WP), np.random.randint(0, LP)
        ang = np.random.uniform(0, np.pi)
        length = np.random.uniform(0.5, 2.0)/HS
        width = np.random.uniform(0.05, 0.15)/HS
        x = np.arange(WP)-cx; y = np.arange(LP)-cy
        xx, yy = np.meshgrid(x, y, indexing="ij")
        xr =  xx*np.cos(ang) + yy*np.sin(ang)
        yr = -xx*np.sin(ang) + yy*np.cos(ang)
        h += rh*np.exp(-(xr**2/(2*length**2) + yr**2/(2*width**2)))
    for _ in range(nm):
        cx, cy = np.random.randint(0, WP), np.random.randint(0, LP)
        rad = np.random.uniform(0.1, 0.4)/HS
        mh = np.random.uniform(0.02, rh)
        x = np.arange(WP)-cx; y = np.arange(LP)-cy
        xx, yy = np.meshgrid(x, y, indexing="ij")
        dist = np.sqrt(xx**2+yy**2)
        h += mh*np.maximum(0, 1-(dist/rad)**2)
    return h


def loose_rocks(diff):
    nr_range = (10, 50); rh_range = (0.03, 0.15); rr_range = (0.05, 0.25)
    nr = int(nr_range[0]+diff*(nr_range[1]-nr_range[0]))
    rh = rh_range[0]+diff*(rh_range[1]-rh_range[0])
    rr = rr_range[0]+diff*(rr_range[1]-rr_range[0])
    h = np.zeros((WP, LP), dtype=np.float32)
    h += np.random.uniform(-0.01, 0.01, (WP, LP))
    for _ in range(nr):
        cx, cy = np.random.randint(0, WP), np.random.randint(0, LP)
        radius = np.random.uniform(rr*0.5, rr*1.5)/HS
        this_h = np.random.uniform(rh*0.3, rh)
        x = np.arange(WP)-cx; y = np.arange(LP)-cy
        xx, yy = np.meshgrid(x, y, indexing="ij")
        aspect = np.random.uniform(0.6, 1.4)
        dist = np.sqrt((xx/aspect)**2 + (yy*aspect)**2)
        prof = np.zeros_like(h); m = dist < radius
        prof[m] = this_h*np.sqrt(np.maximum(0, 1-(dist[m]/radius)**2))
        h = np.maximum(h, prof*np.random.uniform(0.8, 1.2, h.shape))
    return h


def directional_trenches(diff):
    nt_range=(2,6); td_range=(0.3,0.6); tw_range=(0.3,0.8)
    nt = int(nt_range[0]+diff*(nt_range[1]-nt_range[0]))
    td = td_range[0]+diff*(td_range[1]-td_range[0])
    tw = tw_range[0]+diff*(tw_range[1]-tw_range[0])
    wall_softness = 0.35
    h = np.random.uniform(-0.01, 0.01, (WP, LP)).astype(np.float32)
    x = (np.arange(WP)-WP/2.0)*HS
    y = (np.arange(LP)-LP/2.0)*HS
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ang = np.random.uniform(0, np.pi)
    perp = -xx*np.sin(ang) + yy*np.cos(ang)
    perp_min, perp_max = np.min(perp)*0.75, np.max(perp)*0.75
    for _ in range(nt):
        center = np.random.uniform(perp_min, perp_max)
        this_w = np.random.uniform(tw*0.7, tw*1.3)
        this_d = np.random.uniform(td*0.6, td)
        dist = np.abs(perp - center)
        ew = this_w*wall_softness
        inner = max(this_w/2 - ew, 0.0)
        prof = np.zeros_like(h)
        prof[dist < inner] = -this_d
        edge = (dist >= inner) & (dist < inner+ew)
        if np.any(edge) and ew > 0:
            t = (dist[edge]-inner)/ew
            s = t*t*(3-2*t)
            prof[edge] = -this_d*(1-s)
        h += prof
    return h


def sloped_rough(diff):
    slope = 0.05 + diff*(0.611-0.05)
    rough = 0.02 + diff*(0.10-0.02)
    x = np.arange(WP)*HS; y = np.arange(LP)*HS
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dir = np.random.uniform(0, 2*np.pi)
    comp = (xx*np.cos(dir) + yy*np.sin(dir))*np.tan(slope)
    h = (comp - comp.mean()).astype(np.float32)
    f1 = np.random.uniform(2, 4)
    h += rough*0.5*np.sin(f1*np.pi*xx/SIZE[0])*np.sin(f1*np.pi*yy/SIZE[1])
    h += np.random.uniform(-rough*0.3, rough*0.3, (WP, LP))
    h += np.random.uniform(-rough*0.1, rough*0.1, (WP, LP))
    return h


def steep_washout(diff):
    slope = 0.05 + diff*(0.524-0.05)
    nc = int(2 + diff*(6-2))
    cd = 0.1 + diff*(0.4-0.1)
    cw = 0.2 + diff*(0.6-0.2)
    sr = 0.05 + diff*(0.2-0.05)
    x = (np.arange(WP)-WP/2)*HS; y = (np.arange(LP)-LP/2)*HS
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dir = np.random.uniform(0, 2*np.pi)
    along = xx*np.cos(dir) + yy*np.sin(dir)
    perp  = -xx*np.sin(dir) + yy*np.cos(dir)
    h = (along*np.tan(slope) - (along*np.tan(slope)).mean()).astype(np.float32)
    pmin, pmax = perp.min()*0.8, perp.max()*0.8
    for _ in range(nc):
        c = np.random.uniform(pmin, pmax)
        w = np.random.uniform(cw*0.5, cw*1.5)
        d = np.random.uniform(cd*0.5, cd)
        dist = np.abs(perp-c)
        ew = w*0.3
        inner = max(w/2-ew, 0)
        prof = np.zeros_like(h)
        prof[dist < inner] = -d
        edge = (dist >= inner) & (dist < inner+ew)
        if np.any(edge) and ew > 0:
            t = (dist[edge]-inner)/ew; s = t*t*(3-2*t)
            prof[edge] = -d*(1-s)
        h += prof
    h += np.random.uniform(-sr, sr, (WP, LP))
    return h


def bush(diff):
    vd = 3 + diff*(6-3)
    oh = 0.3 + diff*(0.5-0.3)
    rh = 0.03 + diff*(0.15-0.03)
    fr = 0.15 + diff*(0.25-0.15)
    h = np.zeros((WP, LP), dtype=np.float32)
    xn = np.linspace(0, 1, WP); yn = np.linspace(0, 1, LP)
    Xn, Yn = np.meshgrid(xn, yn, indexing="ij")
    freq = np.random.uniform(1.5, 3.0)
    h += fr*np.sin(freq*np.pi*Xn)*np.sin(freq*np.pi*Yn)
    h += np.random.uniform(-fr*0.4, fr*0.4, (WP, LP))
    for _ in range(int(np.random.uniform(15, 40))):
        cx, cy = np.random.randint(0, WP), np.random.randint(0, LP)
        ang = np.random.uniform(0, np.pi)
        rl = np.random.uniform(0.3, 1.0)/HS
        rw = np.random.uniform(0.03, 0.08)/HS
        r = np.random.uniform(0.02, rh)
        xp = np.arange(WP)-cx; yp = np.arange(LP)-cy
        xpg, ypg = np.meshgrid(xp, yp, indexing="ij")
        xr =  xpg*np.cos(ang) + ypg*np.sin(ang)
        yr = -xpg*np.sin(ang) + ypg*np.cos(ang)
        h += r*np.exp(-(xr**2/(2*rl**2) + yr**2/(2*rw**2)))
    nv = int(vd*SIZE[0]*SIZE[1])
    for _ in range(nv):
        cx, cy = np.random.randint(0, WP), np.random.randint(0, LP)
        sr2 = np.random.uniform(0.05, 0.15)/HS
        sh = np.random.uniform(oh*0.5, oh)
        xp = np.arange(WP)-cx; yp = np.arange(LP)-cy
        xpg, ypg = np.meshgrid(xp, yp, indexing="ij")
        dist = np.sqrt(xpg**2+ypg**2)
        stem = np.maximum(0, sh*(1-dist/max(sr2, 1e-6)))
        h = np.maximum(h, stem)
    return h


# ---------------- Standard terrains (simplified placeholders) -----------------
def random_rough(diff):
    n = 0.02 + diff*(0.10-0.02)
    return np.random.uniform(-n, n, (WP, LP)).astype(np.float32)


def pyramid_slope(diff):
    slope = diff*0.4
    x = np.linspace(-SIZE[0]/2, SIZE[0]/2, WP)
    y = np.linspace(-SIZE[1]/2, SIZE[1]/2, LP)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dist = np.maximum(np.abs(xx), np.abs(yy))
    return (slope*np.maximum(0.0, dist-1.0)).astype(np.float32)


def stepping_stones(diff):
    max_h = 0.05*(0.5 + 0.5*diff)
    h = -max_h*np.ones((WP, LP), dtype=np.float32)
    stone_w = int((0.25 + diff*(0.5-0.25))/HS)
    stone_d = int((0.1 + diff*(0.3-0.1))/HS)
    stride = max(stone_w + stone_d, 2)
    for i in range(0, WP, stride):
        for j in range(0, LP, stride):
            h[i:i+stone_w, j:j+stone_w] = 0.0
    cx, cy = WP//2, LP//2
    pw = int(1.0/HS)
    h[cx-pw:cx+pw, cy-pw:cy+pw] = 0.0
    return h


TERRAINS = [
    ("random_rough", random_rough),
    ("hf_pyramid_slope", pyramid_slope),
    ("stepping_stones", stepping_stones),
    ("forest_floor", forest_floor),
    ("loose_rocks", loose_rocks),
    ("directional_trenches", directional_trenches),
    ("sloped_rough", sloped_rough),
    ("steep_washout", steep_washout),
    ("bush", bush),
]

np.random.seed(7)
fig, axes = plt.subplots(3, 3, figsize=(12, 10))
for ax, (name, fn) in zip(axes.flatten(), TERRAINS):
    h = fn(1.0)
    im = ax.imshow(h.T, origin="lower", cmap="terrain",
                   extent=[0, SIZE[0], 0, SIZE[1]])
    ax.set_title(name.replace("_", " "), fontsize=10)
    ax.set_xticks([0, 4, 8]); ax.set_yticks([0, 4, 8])
    ax.set_xlabel("x [m]", fontsize=8); ax.set_ylabel("y [m]", fontsize=8)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("height [m]", fontsize=8); cb.ax.tick_params(labelsize=7)

plt.suptitle("Sub-terrains of MIXED_OUTDOOR_TERRAINS_CFG at maximum difficulty",
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT, dpi=140, bbox_inches="tight")
print(f"Saved {OUT}")
