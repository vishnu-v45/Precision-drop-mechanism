"""
Standalone kinematic analysis for the Whitworth quick-return mechanism.

This file follows the geometry used in b.py and evaluates the mechanism at
the three output orientations theta = 0, 45, and 90 degrees.

It has no third-party dependencies. Run it with:

    python kinematic_analysis.py

Outputs written next to this file:
  - kinematic_analysis_diagrams.svg
  - kinematic_analysis_report.txt
  - kinematic_analysis_data.csv

Convention:
  - The crank angle phi is positive counter-clockwise.
  - The output angle theta is the same clockwise disk angle used by b.py.
  - The driving crank is assumed to run at omega2 = 1 rad/s and alpha2 = 0.
    Velocities scale linearly with omega2. Accelerations scale with omega2^2
    when alpha2 remains zero.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Mechanism constants copied from the user's animation.
# ---------------------------------------------------------------------------
D_FIX = 60.0
R_CRANK = 30.0
L_ARM = 25.0
X_COLUMN = -35.0

DROP45 = 5.0
DROP90 = 15.0

OMEGA2 = 1.0
ALPHA2 = 0.0

TARGET_THETA_DEG = (0.0, 45.0, 90.0)

O2 = (0.0, 0.0)
O4 = (D_FIX, 0.0)

ROOT = Path(__file__).resolve().parent
SVG_PATH = ROOT / "kinematic_analysis_diagrams.svg"
REPORT_PATH = ROOT / "kinematic_analysis_report.txt"
CSV_PATH = ROOT / "kinematic_analysis_data.csv"

Vec = tuple[float, float]


@dataclass(frozen=True)
class Mechanism:
    by_max: float
    by_min: float
    phi_start: float
    phi_bottom: float
    fwd_arc: float
    ret_arc: float
    qr_ratio: float
    r_p: float
    beta_body: float
    o5: Vec
    l5: float
    a_c: float
    b_c: float


@dataclass(frozen=True)
class AnalysisResult:
    theta_deg: float
    theta: float
    phi: float
    drop: float
    theta_dot: float
    theta_ddot: float
    rod_omega: float
    rod_alpha: float
    positions: dict[str, Vec]
    velocities: dict[str, Vec]
    accelerations: dict[str, Vec]
    residuals: dict[str, float]


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1])


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1])


def mul(s: float, a: Vec) -> Vec:
    return (s * a[0], s * a[1])


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross2(a: Vec, b: Vec) -> float:
    """Scalar z-component of the 2D cross product a x b."""
    return a[0] * b[1] - a[1] * b[0]


def norm(a: Vec) -> float:
    return math.hypot(a[0], a[1])


def unit(a: Vec) -> Vec:
    length = norm(a)
    if length <= 1e-12:
        raise ValueError("Cannot normalize a zero vector.")
    return (a[0] / length, a[1] / length)


def perp(a: Vec) -> Vec:
    """Rotate a 2D vector by +90 degrees."""
    return (-a[1], a[0])


def vec_from_angle(angle: float) -> Vec:
    return (math.cos(angle), math.sin(angle))


def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def vector_text(v: Vec) -> str:
    return f"({v[0]: .6f}, {v[1]: .6f})"


def base_kinematics(phi: float) -> dict[str, Vec | float]:
    """Position, velocity, and acceleration through the Whitworth portion."""
    a_pos = (R_CRANK * math.cos(phi), R_CRANK * math.sin(phi))
    a_vel = mul(OMEGA2, perp(a_pos))
    a_acc = add(mul(ALPHA2, perp(a_pos)), mul(-OMEGA2**2, a_pos))

    slot = sub(a_pos, O4)
    rho = norm(slot)
    if rho <= 1e-12:
        raise ValueError("A coincides with O4; slot angle is undefined.")

    e_slot = unit(slot)
    n_slot = perp(e_slot)

    rho_dot = dot(slot, a_vel) / rho
    rho_ddot = (dot(a_vel, a_vel) + dot(slot, a_acc) - rho_dot**2) / rho

    psi = math.atan2(slot[1], slot[0])
    psi_dot = cross2(slot, a_vel) / rho**2

    slot_acc_cross_rate = cross2(slot, a_acc)
    rho2_dot = 2.0 * dot(slot, a_vel)
    psi_ddot = (slot_acc_cross_rate * rho**2 - cross2(slot, a_vel) * rho2_dot) / rho**4

    b_pos = add(O4, mul(L_ARM, e_slot))
    b_vel = mul(L_ARM * psi_dot, n_slot)
    b_acc = add(mul(L_ARM * psi_ddot, n_slot), mul(-L_ARM * psi_dot**2, e_slot))

    c_pos = (X_COLUMN, b_pos[1])
    c_vel = (0.0, b_vel[1])
    c_acc = (0.0, b_acc[1])

    # Rebuild A from polar slot coordinates. These residuals prove that the
    # slotted-link velocity and acceleration equations close correctly.
    a_vel_from_slot = add(mul(rho_dot, e_slot), mul(rho * psi_dot, n_slot))
    a_acc_from_slot = add(
        mul(rho_ddot - rho * psi_dot**2, e_slot),
        mul(rho * psi_ddot + 2.0 * rho_dot * psi_dot, n_slot),
    )

    return {
        "A": a_pos,
        "B": b_pos,
        "C": c_pos,
        "vA": a_vel,
        "vB": b_vel,
        "vC": c_vel,
        "aA": a_acc,
        "aB": b_acc,
        "aC": c_acc,
        "psi": psi,
        "psi_dot": psi_dot,
        "psi_ddot": psi_ddot,
        "rho": rho,
        "rho_dot": rho_dot,
        "rho_ddot": rho_ddot,
        "e_slot": e_slot,
        "n_slot": n_slot,
        "slot_velocity_residual": sub(a_vel, a_vel_from_slot),
        "slot_acceleration_residual": sub(a_acc, a_acc_from_slot),
    }


def quadratic_drop_coeffs(d45: float, d90: float) -> tuple[float, float]:
    b_c = (d90 - 2.0 * d45) / (8100.0 - 4050.0)
    a_c = (d45 - 2025.0 * b_c) / 45.0
    return a_c, b_c


def compute_mechanism() -> Mechanism:
    """Compute the fixed geometry and disk-drive fit used by b.py."""
    # Exact stroke endpoints for r_crank=30 and d_fix=60 are 60 and 300 deg.
    if abs(R_CRANK / D_FIX) <= 1.0:
        phi_start = math.acos(R_CRANK / D_FIX)
        phi_bottom = 2.0 * math.pi - phi_start
    else:
        samples = 7200
        phis = [2.0 * math.pi * i / samples for i in range(samples)]
        by_values = [base_kinematics(phi)["B"][1] for phi in phis]
        phi_start = phis[by_values.index(max(by_values))]
        phi_bottom = phis[by_values.index(min(by_values))]

    top = base_kinematics(phi_start)
    bottom = base_kinematics(phi_bottom)
    by_max = float(top["B"][1])
    by_min = float(bottom["B"][1])

    fwd_arc = (phi_bottom - phi_start) % (2.0 * math.pi)
    ret_arc = 2.0 * math.pi - fwd_arc
    qr_ratio = fwd_arc / ret_arc

    r_p = clip(18.0 * (DROP90 / 15.0), 6.0, 45.0)
    beta_body = math.radians(150.0)

    p_top = (
        X_COLUMN + r_p * math.cos(beta_body),
        by_max + r_p * math.sin(beta_body),
    )
    p_bot = (
        X_COLUMN + r_p * math.cos(beta_body - math.pi / 2.0),
        by_min + r_p * math.sin(beta_body - math.pi / 2.0),
    )

    mid = mul(0.5, add(p_top, p_bot))
    chord = sub(p_bot, p_top)
    chord_perp = unit(perp(chord))

    off = -20.0 * (DROP90 / 15.0)
    o5 = add(mid, mul(off, chord_perp))
    l5 = norm(sub(o5, p_top))

    def angle_check(cy: float, o5_local: Vec, l5_local: float) -> float:
        dx = X_COLUMN - o5_local[0]
        dy = cy - o5_local[1]
        rc = math.hypot(dx, dy)
        k_val = (l5_local**2 - dx**2 - dy**2 - r_p**2) / (2.0 * r_p)
        ratio = clip(k_val / rc, -1.0, 1.0)
        alpha = math.atan2(dy, dx) + math.acos(ratio)
        return beta_body - alpha

    top_err = abs(math.degrees(angle_check(by_max, o5, l5)))
    bot_err = abs(math.degrees(angle_check(by_min, o5, l5)) - 90.0)
    if top_err > 5.0 or bot_err > 5.0:
        o5 = sub(mid, mul(off, chord_perp))
        l5 = norm(sub(o5, p_top))

    a_c, b_c = quadratic_drop_coeffs(DROP45, DROP90)

    return Mechanism(
        by_max=by_max,
        by_min=by_min,
        phi_start=phi_start,
        phi_bottom=phi_bottom,
        fwd_arc=fwd_arc,
        ret_arc=ret_arc,
        qr_ratio=qr_ratio,
        r_p=r_p,
        beta_body=beta_body,
        o5=o5,
        l5=l5,
        a_c=a_c,
        b_c=b_c,
    )


def disk_angle_from_cy(cy: float, mech: Mechanism) -> float:
    """Return theta in radians, using the same assembly branch as b.py."""
    dx = X_COLUMN - mech.o5[0]
    dy = cy - mech.o5[1]
    rc = math.hypot(dx, dy)
    if rc <= 1e-12:
        raise ValueError("C coincides with O5; disk angle is undefined.")

    k_val = (mech.l5**2 - dx**2 - dy**2 - mech.r_p**2) / (2.0 * mech.r_p)
    ratio = k_val / rc
    if ratio < -1.0 - 1e-9 or ratio > 1.0 + 1e-9:
        raise ValueError(f"Disk loop cannot close at Cy={cy:.8f}.")
    ratio = clip(ratio, -1.0, 1.0)
    alpha = math.atan2(dy, dx) + math.acos(ratio)
    return mech.beta_body - alpha


def cy_for_theta(theta: float, mech: Mechanism) -> float:
    """Solve the O5-P rod closure for slider height Cy at a target theta."""
    if abs(theta) <= 1e-12:
        return mech.by_max
    if abs(theta - math.pi / 2.0) <= 1e-12:
        return mech.by_min

    q = mech.beta_body - theta
    pin_x = X_COLUMN + mech.r_p * math.cos(q)
    dx = pin_x - mech.o5[0]
    radicand = mech.l5**2 - dx**2
    if radicand < -1e-9:
        raise ValueError(f"No real Cy closes the O5-P rod at theta={math.degrees(theta):.3f} deg.")

    root = math.sqrt(max(radicand, 0.0))
    candidates: list[tuple[float, float]] = []
    for sign in (1.0, -1.0):
        cy = mech.o5[1] - mech.r_p * math.sin(q) + sign * root
        if mech.by_min - 1e-7 <= cy <= mech.by_max + 1e-7:
            theta_check = disk_angle_from_cy(cy, mech)
            candidates.append((abs(theta_check - theta), cy))

    if not candidates:
        raise ValueError(f"No Cy root lies inside the slider stroke for theta={math.degrees(theta):.3f} deg.")

    candidates.sort(key=lambda item: item[0])
    err, cy = candidates[0]
    if err > 1e-6:
        raise ValueError(
            f"Best Cy root gives theta error {math.degrees(err):.6f} deg "
            f"at theta={math.degrees(theta):.3f} deg."
        )
    return cy


def phi_for_cy_forward(cy: float, mech: Mechanism) -> float:
    """Find the forward-stroke crank angle that gives the requested Cy."""
    if abs(cy - mech.by_max) <= 1e-10:
        return mech.phi_start
    if abs(cy - mech.by_min) <= 1e-10:
        return mech.phi_bottom

    lo = mech.phi_start
    hi = mech.phi_bottom

    def f(phi: float) -> float:
        return float(base_kinematics(phi)["B"][1] - cy)

    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo * f_hi > 0.0:
        raise ValueError(f"Cy={cy:.8f} is not bracketed on the forward stroke.")

    for _ in range(90):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if abs(f_mid) <= 1e-12:
            return mid
        if f_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def drop_values(theta: float, theta_dot: float, theta_ddot: float, mech: Mechanism) -> tuple[float, float, float]:
    """Drop, drop velocity, and drop acceleration for the panel-2 object center."""
    theta_deg = math.degrees(theta)
    rad_to_deg = 180.0 / math.pi
    drop = mech.a_c * theta_deg + mech.b_c * theta_deg**2
    ddrop_dtheta = (mech.a_c + 2.0 * mech.b_c * theta_deg) * rad_to_deg
    d2drop_dtheta2 = 2.0 * mech.b_c * rad_to_deg**2
    drop_dot = ddrop_dtheta * theta_dot
    drop_ddot = ddrop_dtheta * theta_ddot + d2drop_dtheta2 * theta_dot**2
    return drop, drop_dot, drop_ddot


def analyze_orientation(theta_deg: float, mech: Mechanism) -> AnalysisResult:
    theta = math.radians(theta_deg)
    cy = cy_for_theta(theta, mech)
    phi = phi_for_cy_forward(cy, mech)
    base = base_kinematics(phi)

    a_pos = base["A"]
    b_pos = base["B"]
    c_pos = base["C"]
    v_a = base["vA"]
    v_b = base["vB"]
    v_c = base["vC"]
    a_a = base["aA"]
    a_b = base["aB"]
    a_c_vec = base["aC"]

    q = mech.beta_body - theta
    e_disk = vec_from_angle(q)
    n_disk = perp(e_disk)

    p_pos = add(c_pos, mul(mech.r_p, e_disk))
    rod = sub(p_pos, mech.o5)
    denom = mech.r_p * dot(rod, n_disk)
    if abs(denom) <= 1e-12:
        raise ValueError(f"Disk velocity equation is singular at theta={theta_deg:.3f} deg.")

    theta_dot = dot(rod, v_c) / denom
    p_vel = sub(v_c, mul(mech.r_p * theta_dot, n_disk))

    theta_ddot = (
        dot(p_vel, p_vel) + dot(rod, a_c_vec) - mech.r_p * theta_dot**2 * dot(rod, e_disk)
    ) / denom
    p_acc = sub(sub(a_c_vec, mul(mech.r_p * theta_ddot, n_disk)), mul(mech.r_p * theta_dot**2, e_disk))

    rod_omega = cross2(rod, p_vel) / mech.l5**2
    rod_alpha = cross2(rod, p_acc) / mech.l5**2

    drop, drop_dot, drop_ddot = drop_values(theta, theta_dot, theta_ddot, mech)

    positions = {
        "O2": O2,
        "O4": O4,
        "O5": mech.o5,
        "A": a_pos,
        "B": b_pos,
        "C": c_pos,
        "P": p_pos,
        "G_arc_mech": c_pos,
        "G_arc_output": (0.0, -drop),
    }
    velocities = {
        "O2": (0.0, 0.0),
        "O4": (0.0, 0.0),
        "O5": (0.0, 0.0),
        "A": v_a,
        "B": v_b,
        "C": v_c,
        "P": p_vel,
        "G_arc_mech": v_c,
        "G_arc_output": (0.0, -drop_dot),
    }
    accelerations = {
        "O2": (0.0, 0.0),
        "O4": (0.0, 0.0),
        "O5": (0.0, 0.0),
        "A": a_a,
        "B": a_b,
        "C": a_c_vec,
        "P": p_acc,
        "G_arc_mech": a_c_vec,
        "G_arc_output": (0.0, -drop_ddot),
    }

    rod_vel_from_o5 = mul(rod_omega, perp(rod))
    rod_acc_from_o5 = sub(mul(rod_alpha, perp(rod)), mul(rod_omega**2, rod))

    residuals = {
        "slot_velocity_residual_norm": norm(base["slot_velocity_residual"]),
        "slot_acceleration_residual_norm": norm(base["slot_acceleration_residual"]),
        "yoke_position_y_residual": c_pos[1] - b_pos[1],
        "yoke_velocity_y_residual": v_c[1] - v_b[1],
        "yoke_acceleration_y_residual": a_c_vec[1] - a_b[1],
        "rod_position_residual_mm": norm(rod) - mech.l5,
        "rod_velocity_radial_residual_mm_s": dot(rod, p_vel) / mech.l5,
        "rod_acceleration_radial_residual_mm_s2": (dot(rod, p_acc) + dot(p_vel, p_vel)) / mech.l5,
        "rod_velocity_vector_residual_norm": norm(sub(p_vel, rod_vel_from_o5)),
        "rod_acceleration_vector_residual_norm": norm(sub(p_acc, rod_acc_from_o5)),
    }

    return AnalysisResult(
        theta_deg=theta_deg,
        theta=theta,
        phi=phi,
        drop=drop,
        theta_dot=theta_dot,
        theta_ddot=theta_ddot,
        rod_omega=rod_omega,
        rod_alpha=rod_alpha,
        positions=positions,
        velocities=velocities,
        accelerations=accelerations,
        residuals=residuals,
    )


# ---------------------------------------------------------------------------
# SVG vector-loop diagram writer.
# ---------------------------------------------------------------------------
PANEL_W = 430
PANEL_H = 315

COLORS = {
    "fixed": "#4b5563",
    "crank": "#d1495b",
    "slot": "#d97706",
    "slider": "#059669",
    "disk": "#2563eb",
    "rod": "#7c3aed",
    "component": "#0891b2",
    "accel": "#b91c1c",
}

MARKERS = {
    "fixed": "arrow_fixed",
    "crank": "arrow_crank",
    "slot": "arrow_slot",
    "slider": "arrow_slider",
    "disk": "arrow_disk",
    "rod": "arrow_rod",
    "component": "arrow_component",
    "accel": "arrow_accel",
}


def escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def panel_origin(row: int, col: int) -> Vec:
    return (24.0 + col * PANEL_W, 62.0 + row * PANEL_H)


def svg_panel_text(parts: list[str], row: int, col: int, x: float, y: float, text: str, size: int = 10, color: str = "#111827") -> None:
    x0, y0 = panel_origin(row, col)
    parts.append(
        f'<text x="{x0 + x:.3f}" y="{y0 + y:.3f}" font-size="{size}" fill="{color}" '
        f'font-family="Arial, sans-serif">{escape(text)}</text>'
    )


def svg_abs_text(parts: list[str], x: float, y: float, text: str, size: int = 10, color: str = "#111827") -> None:
    parts.append(
        f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" '
        f'font-family="Arial, sans-serif">{escape(text)}</text>'
    )


def add_panel_frame(parts: list[str], row: int, col: int) -> None:
    x0, y0 = panel_origin(row, col)
    parts.append(
        f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{PANEL_W - 18:.3f}" height="{PANEL_H - 24:.3f}" '
        f'fill="#ffffff" stroke="#d1d5db" stroke-width="1" rx="4" />'
    )
    parts.append(
        f'<line x1="{x0 + 14:.3f}" y1="{y0 + 160:.3f}" x2="{x0 + PANEL_W - 34:.3f}" y2="{y0 + 160:.3f}" '
        'stroke="#e5e7eb" stroke-width="1" />'
    )


def loop_points(vectors: list[tuple[str, Vec, str]]) -> list[Vec]:
    points = [(0.0, 0.0)]
    current = (0.0, 0.0)
    for _, vector, _ in vectors:
        current = add(current, vector)
        points.append(current)
    return points


def loop_residual(vectors: list[tuple[str, Vec, str]]) -> Vec:
    current = (0.0, 0.0)
    for _, vector, _ in vectors:
        current = add(current, vector)
    return current


def map_loop_point(point: Vec, points: list[Vec], box: tuple[float, float, float, float], row: int, col: int) -> Vec:
    x0_panel, y0_panel = panel_origin(row, col)
    box_x, box_y, box_w, box_h = box
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)
    scale = 0.82 * min(box_w / span_x, box_h / span_y)
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    center_x = x0_panel + box_x + 0.5 * box_w
    center_y = y0_panel + box_y + 0.5 * box_h
    return (center_x + (point[0] - mid_x) * scale, center_y - (point[1] - mid_y) * scale)


def svg_loop_arrow(
    parts: list[str],
    start: Vec,
    end: Vec,
    color: str,
    marker: str,
    width: float = 2.2,
    dash: str | None = None,
) -> None:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(
        f'<line x1="{start[0]:.3f}" y1="{start[1]:.3f}" x2="{end[0]:.3f}" y2="{end[1]:.3f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="round" '
        f'marker-end="url(#{marker})"{dash_attr} />'
    )


def draw_closure_loop(
    parts: list[str],
    row: int,
    col: int,
    box: tuple[float, float, float, float],
    title: str,
    equation: str,
    vectors: list[tuple[str, Vec, str]],
    units: str,
) -> None:
    x0_panel, y0_panel = panel_origin(row, col)
    box_x, box_y, box_w, box_h = box
    points = loop_points(vectors)
    residual = loop_residual(vectors)
    residual_mag = norm(residual)

    parts.append(
        f'<rect x="{x0_panel + box_x:.3f}" y="{y0_panel + box_y:.3f}" width="{box_w:.3f}" height="{box_h:.3f}" '
        f'fill="#f9fafb" stroke="#eef2f7" stroke-width="1" rx="4" />'
    )
    svg_abs_text(parts, x0_panel + box_x, y0_panel + box_y - 19.0, title, 10, "#111827")
    svg_abs_text(parts, x0_panel + box_x, y0_panel + box_y - 6.0, equation, 8, "#4b5563")

    mapped = [map_loop_point(point, points, box, row, col) for point in points]

    # Faint closure polygon under the vectors makes the head-to-tail path obvious.
    path_points = " ".join(f"{p[0]:.3f},{p[1]:.3f}" for p in mapped)
    parts.append(
        f'<polyline points="{path_points}" fill="none" stroke="#d1d5db" stroke-width="1.0" stroke-dasharray="3 3" />'
    )

    for index, (label, _, color_key) in enumerate(vectors):
        color = COLORS[color_key]
        marker = MARKERS[color_key]
        svg_loop_arrow(parts, mapped[index], mapped[index + 1], color, marker)
        mid = (0.5 * (mapped[index][0] + mapped[index + 1][0]), 0.5 * (mapped[index][1] + mapped[index + 1][1]))
        svg_abs_text(parts, mid[0] + 4.0, mid[1] - 4.0, label, 8, color)

    start = mapped[0]
    end = mapped[-1]
    parts.append(f'<circle cx="{start[0]:.3f}" cy="{start[1]:.3f}" r="3.0" fill="#111827" />')
    parts.append(f'<circle cx="{end[0]:.3f}" cy="{end[1]:.3f}" r="3.0" fill="#ffffff" stroke="#111827" stroke-width="1.3" />')
    svg_loop_arrow(parts, end, start, "#111827", "arrow_black", width=1.1, dash="4 3")
    svg_abs_text(
        parts,
        x0_panel + box_x,
        y0_panel + box_y + box_h + 13.0,
        f"residual = {residual_mag:.3e} {units}",
        8,
        "#111827",
    )


def position_loops(result: AnalysisResult) -> list[tuple[str, str, list[tuple[str, Vec, str]], str]]:
    p = result.positions
    slot_vectors = [
        ("O2O4", O4, "fixed"),
        ("O4A = rho e", sub(p["A"], O4), "slot"),
        ("AO2 = -r2", mul(-1.0, p["A"]), "crank"),
    ]
    disk_vectors = [
        ("O5C", sub(p["C"], p["O5"]), "slider"),
        ("CP", sub(p["P"], p["C"]), "disk"),
        ("PO5", sub(p["O5"], p["P"]), "rod"),
    ]
    return [
        ("Whitworth position loop", "O2O4 + O4A + AO2 = 0", slot_vectors, "mm"),
        ("Disk-drive position loop", "O5C + CP + PO5 = 0", disk_vectors, "mm"),
    ]


def velocity_loops(result: AnalysisResult) -> list[tuple[str, str, list[tuple[str, Vec, str]], str]]:
    base = base_kinematics(result.phi)
    rho = float(base["rho"])
    rho_dot = float(base["rho_dot"])
    psi_dot = float(base["psi_dot"])
    e_slot = base["e_slot"]
    n_slot = base["n_slot"]
    v_a = result.velocities["A"]
    v_c = result.velocities["C"]
    v_p = result.velocities["P"]
    slot_vectors = [
        ("rho_dot e", mul(rho_dot, e_slot), "component"),
        ("rho psi_dot n", mul(rho * psi_dot, n_slot), "slot"),
        ("-vA", mul(-1.0, v_a), "crank"),
    ]
    disk_vectors = [
        ("vC = vG", v_c, "slider"),
        ("vP/C", sub(v_p, v_c), "disk"),
        ("-vP/O5", mul(-1.0, v_p), "rod"),
    ]
    return [
        ("Slot velocity loop", "rho_dot e + rho psi_dot n - vA = 0", slot_vectors, "mm/s"),
        ("Disk velocity loop", "vC + vP/C - vP/O5 = 0", disk_vectors, "mm/s"),
    ]


def acceleration_loops(result: AnalysisResult) -> list[tuple[str, str, list[tuple[str, Vec, str]], str]]:
    base = base_kinematics(result.phi)
    rho = float(base["rho"])
    rho_dot = float(base["rho_dot"])
    rho_ddot = float(base["rho_ddot"])
    psi_dot = float(base["psi_dot"])
    psi_ddot = float(base["psi_ddot"])
    e_slot = base["e_slot"]
    n_slot = base["n_slot"]
    a_a = result.accelerations["A"]
    a_c = result.accelerations["C"]
    a_p = result.accelerations["P"]
    slot_vectors = [
        ("(rho_ddot-rho psi_dot^2)e", mul(rho_ddot - rho * psi_dot**2, e_slot), "component"),
        ("(rho psi_ddot+2rho_dot psi_dot)n", mul(rho * psi_ddot + 2.0 * rho_dot * psi_dot, n_slot), "slot"),
        ("-aA", mul(-1.0, a_a), "accel"),
    ]
    disk_vectors = [
        ("aC = aG", a_c, "slider"),
        ("aP/C", sub(a_p, a_c), "disk"),
        ("-aP/O5", mul(-1.0, a_p), "rod"),
    ]
    return [
        ("Slot acceleration loop", "a_rel + a_tan/cor - aA = 0", slot_vectors, "mm/s^2"),
        ("Disk acceleration loop", "aC + aP/C - aP/O5 = 0", disk_vectors, "mm/s^2"),
    ]


def draw_loop_panel(
    parts: list[str],
    row: int,
    col: int,
    header: str,
    result: AnalysisResult,
    loops: list[tuple[str, str, list[tuple[str, Vec, str]], str]],
) -> None:
    add_panel_frame(parts, row, col)
    svg_panel_text(parts, row, col, 12, 20, header, 12, "#111827")
    svg_panel_text(
        parts,
        row,
        col,
        12,
        36,
        f"theta={result.theta_deg:.0f} deg, phi={math.degrees(result.phi):.3f} deg",
        9,
        "#374151",
    )
    draw_closure_loop(parts, row, col, (24.0, 72.0, PANEL_W - 66.0, 70.0), *loops[0])
    draw_closure_loop(parts, row, col, (24.0, 192.0, PANEL_W - 66.0, 70.0), *loops[1])


def make_diagrams(results: list[AnalysisResult]) -> None:
    width = 24 + 3 * PANEL_W
    height = 88 + 3 * PANEL_H
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
    ]
    for color_key, marker_id in MARKERS.items():
        color = COLORS[color_key]
        parts.extend(
            [
                f'<marker id="{marker_id}" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="strokeWidth">',
                f'<path d="M0,0 L10,4 L0,8 Z" fill="{color}" />',
                "</marker>",
            ]
        )
    parts.extend(
        [
            '<marker id="arrow_black" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="strokeWidth">',
            '<path d="M0,0 L10,4 L0,8 Z" fill="#111827" />',
            "</marker>",
            "</defs>",
            '<rect x="0" y="0" width="100%" height="100%" fill="#f8fafc" />',
            '<text x="24" y="32" font-size="20" font-weight="700" fill="#111827" font-family="Arial, sans-serif">'
            "Whitworth quick-return head-to-tail kinematic closure diagrams</text>",
            '<text x="24" y="51" font-size="11" fill="#4b5563" font-family="Arial, sans-serif">'
            "Each small polygon is drawn vector-by-vector; the dashed final segment shows the numerical closure residual.</text>",
        ]
    )

    for row, result in enumerate(results):
        draw_loop_panel(parts, row, 0, "Position vector loops", result, position_loops(result))
        draw_loop_panel(parts, row, 1, "Velocity vector loops", result, velocity_loops(result))
        draw_loop_panel(parts, row, 2, "Acceleration vector loops", result, acceleration_loops(result))

        svg_panel_text(parts, row, 2, 12, 54, f"theta_dot={result.theta_dot:.6f} rad/s", 8, "#111827")
        svg_panel_text(parts, row, 2, 190, 54, f"theta_ddot={result.theta_ddot:.6f} rad/s^2", 8, "#111827")

    parts.append("</svg>")
    SVG_PATH.write_text("\n".join(parts), encoding="utf-8")


def write_report(results: list[AnalysisResult], mech: Mechanism) -> None:
    lines: list[str] = []
    lines.append("Whitworth quick-return kinematic analysis")
    lines.append("=" * 45)
    lines.append("")
    lines.append("Assumptions")
    lines.append(f"  omega2 = {OMEGA2:.6f} rad/s, alpha2 = {ALPHA2:.6f} rad/s^2")
    lines.append("  theta is the clockwise output disk angle used in b.py.")
    lines.append("  G_arc_mech is the center of the circular arc carried by the mechanism; it is C.")
    lines.append("  G_arc_output is the same arc center in the panel-2 drop plot: (0, -drop).")
    lines.append("")
    lines.append("Fixed geometry")
    lines.append(f"  O2 = {vector_text(O2)} mm")
    lines.append(f"  O4 = {vector_text(O4)} mm")
    lines.append(f"  O5 = {vector_text(mech.o5)} mm")
    lines.append(f"  O2-O4 = {D_FIX:.6f} mm")
    lines.append(f"  O2-A  = {R_CRANK:.6f} mm")
    lines.append(f"  O4-B  = {L_ARM:.6f} mm")
    lines.append(f"  C-P   = {mech.r_p:.6f} mm")
    lines.append(f"  O5-P  = {mech.l5:.6f} mm")
    lines.append(f"  Forward arc = {math.degrees(mech.fwd_arc):.6f} deg")
    lines.append(f"  Return arc  = {math.degrees(mech.ret_arc):.6f} deg")
    lines.append(f"  QR ratio    = {mech.qr_ratio:.6f} : 1")
    lines.append("")

    for result in results:
        lines.append("-" * 72)
        lines.append(f"Output orientation theta = {result.theta_deg:.3f} deg")
        lines.append(f"  crank angle phi       = {math.degrees(result.phi):.9f} deg")
        lines.append(f"  drop                  = {result.drop:.9f} mm")
        lines.append(f"  theta_dot             = {result.theta_dot:.9f} rad/s")
        lines.append(f"  theta_ddot            = {result.theta_ddot:.9f} rad/s^2")
        lines.append(f"  O5-P rod omega        = {result.rod_omega:.9f} rad/s")
        lines.append(f"  O5-P rod alpha        = {result.rod_alpha:.9f} rad/s^2")
        lines.append("")
        lines.append("  Joint / point values")
        lines.append(
            "  point          x_mm          y_mm          vx_mm_s       vy_mm_s       ax_mm_s2      ay_mm_s2"
        )
        point_order = ["O2", "O4", "O5", "A", "B", "C", "P", "G_arc_mech", "G_arc_output"]
        for name in point_order:
            p = result.positions[name]
            v = result.velocities[name]
            a = result.accelerations[name]
            lines.append(
                f"  {name:<12}"
                f"{p[0]:>13.6f}{p[1]:>13.6f}"
                f"{v[0]:>14.6f}{v[1]:>14.6f}"
                f"{a[0]:>14.6f}{a[1]:>14.6f}"
            )
        lines.append("")
        lines.append("  Loop-closure residuals")
        for key, value in result.residuals.items():
            lines.append(f"  {key:<45} {value: .12e}")
        lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_csv(results: list[AnalysisResult]) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "theta_deg",
                "phi_deg",
                "point",
                "x_mm",
                "y_mm",
                "vx_mm_s",
                "vy_mm_s",
                "ax_mm_s2",
                "ay_mm_s2",
            ]
        )
        for result in results:
            for name, p in result.positions.items():
                v = result.velocities[name]
                a = result.accelerations[name]
                writer.writerow(
                    [
                        f"{result.theta_deg:.9f}",
                        f"{math.degrees(result.phi):.9f}",
                        name,
                        f"{p[0]:.12f}",
                        f"{p[1]:.12f}",
                        f"{v[0]:.12f}",
                        f"{v[1]:.12f}",
                        f"{a[0]:.12f}",
                        f"{a[1]:.12f}",
                    ]
                )


def main() -> None:
    mech = compute_mechanism()
    results = [analyze_orientation(theta_deg, mech) for theta_deg in TARGET_THETA_DEG]
    make_diagrams(results)
    write_report(results, mech)
    write_csv(results)

    print("Kinematic analysis complete.")
    print(f"  Diagram: {SVG_PATH}")
    print(f"  Report : {REPORT_PATH}")
    print(f"  CSV    : {CSV_PATH}")


if __name__ == "__main__":
    main()