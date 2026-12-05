"""Shared administrative-boundary overlay for the map figures.

Every stage that draws a Nairobi map calls `draw_admin(ax)` so the frame comes
from one place: `analysis/out/nairobi_admin.geojson` written by stage 22. If the
boundary file is missing the helper returns False and the caller still renders —
a missing frame must never break a figure.

Usage:
    from admin_plot import draw_admin, frame_admin
    draw_admin(ax)          # county outline + sub-county lines + labels
    frame_admin(ax)         # set xlim/ylim to the county bounds
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADMIN = ROOT / "analysis" / "out" / "nairobi_admin.geojson"

COUNTY_EDGE = "#0b1220"
SUBCOUNTY_EDGE = "#31445a"
LABEL = "#2c3e50"


def _load():
    import geopandas as gpd
    if not ADMIN.exists():
        return None
    return gpd.read_file(ADMIN)


def draw_admin(ax, labels: bool = True, wards: bool = False) -> bool:
    """Overlay county + sub-county boundaries on a matplotlib axis.

    Labels are placed greedily by polygon size (largest first) with a real
    renderer bbox test, so a crowded centre drops the small sub-county names
    instead of printing them on top of each other. Nairobi has 17 sub-counties
    packed into ~700 km^2; naive labelling at one size is unreadable.
    """
    g = _load()
    if g is None:
        return False
    try:
        g[g.level == 1].boundary.plot(ax=ax, color=COUNTY_EDGE, linewidth=1.7, zorder=5)
        g[g.level == 2].boundary.plot(ax=ax, color=SUBCOUNTY_EDGE, linewidth=0.9,
                                      zorder=4)
        if wards:
            g[g.level == 3].boundary.plot(ax=ax, color="#93a7b9", linewidth=0.3,
                                          zorder=3)
        if labels:
            _place_labels(ax, g[g.level == 2])
        return True
    except Exception:
        return False


def _place_labels(ax, subs) -> None:
    import numpy as np

    fig = ax.figure
    fig.canvas.draw()                      # need a live renderer for bboxes
    renderer = fig.canvas.get_renderer()

    subs = subs.copy()
    # project for the area ranking; a geographic-CRS area is meaningless
    subs["area_m2"] = subs.to_crs("EPSG:32737").geometry.area
    subs = subs.sort_values("area_m2", ascending=False)

    # font size scales with polygon area: big rural sub-counties get 7.5pt,
    # the tiny central ones 5pt and are the first to be dropped on collision.
    areas = subs["area_m2"].to_numpy(dtype=float)
    lo, hi = float(areas.min()), float(areas.max())
    placed: list = []
    leftovers: list = []

    for row in subs.itertuples():
        p = row.geometry.representative_point()
        frac = (float(row.area_m2) - lo) / (hi - lo) if hi > lo else 1.0
        base = 5.0 + 2.6 * float(np.sqrt(frac))
        for size in (base, base * 0.78):
            txt = ax.text(p.x, p.y, row.name, fontsize=size, color=LABEL,
                          ha="center", va="center", zorder=7,
                          path_effects=_halo())
            bb = txt.get_window_extent(renderer=renderer).expanded(1.12, 1.35)
            if not any(bb.overlaps(o) for o in placed):
                placed.append(bb)
                break
            txt.remove()
        else:
            leftovers.append((row, p))

    # The central sub-counties (Kamukunji, Starehe, Embakasi Central) are a few
    # km^2 each — their names cannot fit inside the polygon at figure scale, so
    # they get a leader line to the nearest free spot instead of being dropped.
    for row, p in leftovers:
        for dist in (0.018, 0.028, 0.040, 0.054, 0.070, 0.088, 0.108, 0.130):
            done = False
            for ang in (90, -90, 45, 135, -45, -135, 0, 180, 60, 120, 30, 150, -30, -150, 15, 165):
                rad = np.radians(ang)
                tx, ty = p.x + dist * np.cos(rad), p.y + dist * np.sin(rad) * 0.62
                txt = ax.annotate(row.name, xy=(p.x, p.y), xytext=(tx, ty),
                                  fontsize=4.8, color=LABEL, ha="center", va="center",
                                  zorder=7, path_effects=_halo(),
                                  arrowprops=dict(arrowstyle="-", lw=0.45,
                                                  color=SUBCOUNTY_EDGE,
                                                  shrinkA=0, shrinkB=0))
                # Text-only extent: Annotation.get_window_extent() includes the
                # arrow patch, which spans the whole leader line and collides with
                # everything between the centroid and the label.
                import matplotlib.text as _mtext
                bb = _mtext.Text.get_window_extent(txt, renderer).expanded(1.06, 1.2)
                if not any(bb.overlaps(o) for o in placed):
                    placed.append(bb)
                    done = True
                    break
                txt.remove()
            if done:
                break


def frame_admin(ax, pad: float = 0.004) -> bool:
    """Set the axis limits to the county bbox so cells never float in empty space."""
    g = _load()
    if g is None:
        return False
    try:
        minx, miny, maxx, maxy = g[g.level == 1].total_bounds
        ax.set_xlim(minx - pad, maxx + pad)
        ax.set_ylim(miny - pad, maxy + pad)
        return True
    except Exception:
        return False


def _halo():
    try:
        import matplotlib.patheffects as pe
        return [pe.withStroke(linewidth=1.4, foreground="white")]
    except Exception:
        return None


def admin_bbox() -> tuple[float, float, float, float] | None:
    g = _load()
    if g is None:
        return None
    return tuple(float(v) for v in g[g.level == 1].total_bounds)
