"""Court geometry, shot families, and zone groups. Coordinates are in feet, hoop at (0, 0)."""

import math

import numpy as np
import pandas as pd

X_MIN, X_MAX = -25.0, 25.0
Y_MIN, Y_MAX = -5.25, 41.75  # baseline and half-court line

ZONE_GROUP = {
    "Restricted Area": "Rim",
    "In The Paint (Non-RA)": "Rim",
    "Mid-Range": "Mid-Range",
    "Left Corner 3": "3-Point",
    "Right Corner 3": "3-Point",
    "Above the Break 3": "3-Point",
    "Backcourt": "Other",
}

_JUMP_WORDS = ("jump", "fadeaway", "bank", "pullup", "pull-up", "step back", "turnaround")


def grid_shape(cell_ft: float) -> tuple[int, int]:
    """Return (rows, columns) of the half-court grid."""
    rows = math.ceil((Y_MAX - Y_MIN) / cell_ft - 1e-9)
    columns = math.ceil((X_MAX - X_MIN) / cell_ft - 1e-9)
    return rows, columns


def cell_index(x_ft: np.ndarray, y_ft: np.ndarray, cell_ft: float) -> np.ndarray:
    """Return the cell of each point. Points on or out of the edge go to the nearest cell."""
    rows, columns = grid_shape(cell_ft)
    ix = np.clip(np.floor((np.asarray(x_ft) - X_MIN) / cell_ft).astype(int), 0, columns - 1)
    iy = np.clip(np.floor((np.asarray(y_ft) - Y_MIN) / cell_ft).astype(int), 0, rows - 1)
    return iy * columns + ix


def cell_centers(cell_ft: float) -> np.ndarray:
    """Return the center (x, y) of each cell, in the sequence of cell_index."""
    rows, columns = grid_shape(cell_ft)
    xs = X_MIN + (np.arange(columns) + 0.5) * cell_ft
    ys = Y_MIN + (np.arange(rows) + 0.5) * cell_ft
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def in_half_court(y_ft: np.ndarray) -> np.ndarray:
    return np.asarray(y_ft) < Y_MAX


def hex_index(
    x_ft: np.ndarray, y_ft: np.ndarray, radius_ft: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the axial (q, r) of the pointy-top hexagon of each point, by cube rounding."""
    x, y = np.asarray(x_ft, dtype=float), np.asarray(y_ft, dtype=float)
    frac_q = (math.sqrt(3) / 3 * x - y / 3) / radius_ft
    frac_r = (2 / 3 * y) / radius_ft
    frac_s = -frac_q - frac_r

    q, r, s = np.rint(frac_q), np.rint(frac_r), np.rint(frac_s)
    dq, dr, ds = np.abs(q - frac_q), np.abs(r - frac_r), np.abs(s - frac_s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)
    return q.astype(int), r.astype(int)


def _family(label: str) -> str:
    text = label.lower()
    if "dunk" in text:
        return "dunk"
    if text.startswith("tip ") or "putback" in text:
        return "putback"
    if "layup" in text:
        return "layup"
    if "hook" in text:
        return "hook"
    if "float" in text:
        return "floater"
    if any(word in text for word in _JUMP_WORDS):
        return "jump_shot"
    return "other"


def shot_family(action_type: pd.Series) -> pd.Series:
    """Map scorer labels to shot families. A new label gets a family from the same rules."""
    return action_type.map({label: _family(label) for label in action_type.unique()})


def zone_group(zone_basic: pd.Series) -> pd.Series:
    """Map zones to the legacy groups. An unknown zone is Other."""
    return zone_basic.map(ZONE_GROUP).fillna("Other")
