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
# SVG diagram writer.
# ---------------------------------------------------------------------------
PANEL_W = 370
PANEL_H = 255
MARGIN = 46
X_MIN = -90.0
X_MAX = 125.0
Y_MIN = -65.0
Y_MAX = 65.0


def escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def panel_origin(row: int, col: int) -> Vec:
    return (24.0 + col * PANEL_W, 62.0 + row * PANEL_H)


def map_point(pt: Vec, row: int, col: int) -> Vec:
    x0, y0 = panel_origin(row, col)
    inner_w = PANEL_W - 2.0 * MARGIN
    inner_h = PANEL_H - 2.0 * MARGIN
    scale = min(inner_w / (X_MAX - X_MIN), inner_h / (Y_MAX - Y_MIN))
    px = x0 + MARGIN + (pt[0] - X_MIN) * scale
    py = y0 + MARGIN + (Y_MAX - pt[1]) * scale
    return (px, py)


def svg_line(parts: list[str], row: int, col: int, a: Vec, b: Vec, color: str, width: float, opacity: float = 1.0) -> None:
    ax, ay = map_point(a, row, col)
    bx, by = map_point(b, row, col)
    parts.append(
        f'<line x1="{ax:.3f}" y1="{ay:.3f}" x2="{bx:.3f}" y2="{by:.3f}" '
        f'stroke="{color}" stroke-width="{width:.2f}" stroke-linecap="round" opacity="{opacity:.3f}" />'
    )


def svg_circle(parts: list[str], row: int, col: int, p: Vec, radius: float, color: str, opacity: float = 1.0) -> None:
    x, y = map_point(p, row, col)
    parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius:.2f}" fill="{color}" opacity="{opacity:.3f}" />')


def svg_text(
    parts: list[str],
    row: int,
    col: int,
    p: Vec,
    text: str,
    size: int = 10,
    color: str = "#111827",
    opacity: float = 1.0,
) -> None:
    x, y = map_point(p, row, col)
    parts.append(
        f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size}" fill="{color}" '
        f'opacity="{opacity:.3f}" font-family="Arial, sans-serif">{escape(text)}</text>'
    )


def svg_panel_text(parts: list[str], row: int, col: int, x: float, y: float, text: str, size: int = 10, color: str = "#111827") -> None:
    x0, y0 = panel_origin(row, col)
    parts.append(
        f'<text x="{x0 + x:.3f}" y="{y0 + y:.3f}" font-size="{size}" fill="{color}" '
        f'font-family="Arial, sans-serif">{escape(text)}</text>'
    )


def svg_arrow(parts: list[str], row: int, col: int, start: Vec, vec: Vec, scale: float, color: str, marker_id: str) -> None:
    if norm(vec) <= 1e-12:
        return
    end = add(start, mul(scale, vec))
    ax, ay = map_point(start, row, col)
    bx, by = map_point(end, row, col)
    parts.append(
        f'<line x1="{ax:.3f}" y1="{ay:.3f}" x2="{bx:.3f}" y2="{by:.3f}" '
        f'stroke="{color}" stroke-width="2.0" marker-end="url(#{marker_id})" opacity="0.95" />'
    )


def draw_mechanism_svg(parts: list[str], row: int, col: int, result: AnalysisResult, opacity: float = 1.0) -> None:
    p = result.positions
    svg_line(parts, row, col, O2, p["A"], "#d1495b", 2.4, opacity)
    svg_line(parts, row, col, O4, p["A"], "#edae49", 1.4, 0.55 * opacity)
    svg_line(parts, row, col, O4, p["B"], "#edae49", 4.5, 0.65 * opacity)
    svg_line(parts, row, col, p["B"], p["C"], "#2a9d8f", 2.2, opacity)
    svg_line(parts, row, col, p["C"], p["P"], "#457b9d", 1.8, opacity)
    svg_line(parts, row, col, p["O5"], p["P"], "#9b5de5", 2.2, opacity)
    svg_line(parts, row, col, (X_COLUMN, Y_MIN), (X_COLUMN, Y_MAX), "#38495a", 1.4, 0.40 * opacity)

    # Small object outline around G = C. The center is what matters for the
    # requested circular-arc-center velocity and acceleration.
    svg_circle(parts, row, col, p["C"], 10.0, "#add8e6", 0.25 * opacity)
    svg_circle(parts, row, col, p["C"], 3.0, "#2a9d8f", opacity)

    labels = [
        ("O2", O2, "#d1495b"),
        ("O4", O4, "#d1495b"),
        ("O5", p["O5"], "#9b5de5"),
        ("A", p["A"], "#06d6a0"),
        ("B", p["B"], "#edae49"),
        ("C/G", p["C"], "#2a9d8f"),
        ("P", p["P"], "#f77f00"),
    ]
    for label, point, color in labels:
        svg_circle(parts, row, col, point, 3.0, color, opacity)
        svg_text(parts, row, col, (point[0] + 2.0, point[1] + 4.0), label, 9, color, opacity)


def add_panel_frame(parts: list[str], row: int, col: int) -> None:
    x0, y0 = panel_origin(row, col)
    parts.append(
        f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{PANEL_W - 18:.3f}" height="{PANEL_H - 24:.3f}" '
        f'fill="#ffffff" stroke="#d1d5db" stroke-width="1" rx="4" />'
    )
    for x in (-50.0, 0.0, 50.0, 100.0):
        svg_line(parts, row, col, (x, Y_MIN), (x, Y_MAX), "#eef2f7", 0.7, 1.0)
    for y in (-50.0, 0.0, 50.0):
        svg_line(parts, row, col, (X_MIN, y), (X_MAX, y), "#eef2f7", 0.7, 1.0)


def draw_vector_panel(parts: list[str], row: int, col: int, result: AnalysisResult, kind: str) -> None:
    draw_mechanism_svg(parts, row, col, result, opacity=0.28)
    vectors = result.velocities if kind == "velocity" else result.accelerations
    color = "#1d4ed8" if kind == "velocity" else "#b91c1c"
    marker_id = "arrow_blue" if kind == "velocity" else "arrow_red"
    moving = ["A", "B", "C", "P"]
    max_mag = max(norm(vectors[name]) for name in moving)
    arrow_scale = 22.0 / max_mag if max_mag > 1e-12 else 1.0

    for name in moving:
        svg_arrow(parts, row, col, result.positions[name], vectors[name], arrow_scale, color, marker_id)
        label = "C/G" if name == "C" else name
        point = result.positions[name]
        svg_text(parts, row, col, (point[0] + 2.0, point[1] - 5.0), label, 9, color)

    units = "mm/s" if kind == "velocity" else "mm/s^2"
    g_vec = vectors["G_arc_output"]
    svg_panel_text(parts, row, col, 12, PANEL_H - 46, f"G output {kind}: {vector_text(g_vec)} {units}", 9, "#111827")
    svg_panel_text(parts, row, col, 12, PANEL_H - 31, f"arrow scale: value x {arrow_scale:.3f}", 9, "#374151")


def make_diagrams(results: list[AnalysisResult]) -> None:
    width = 24 + 3 * PANEL_W
    height = 88 + 3 * PANEL_H
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<defs>",
        '<marker id="arrow_blue" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="strokeWidth">',
        '<path d="M0,0 L10,4 L0,8 Z" fill="#1d4ed8" />',
        "</marker>",
        '<marker id="arrow_red" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto" markerUnits="strokeWidth">',
        '<path d="M0,0 L10,4 L0,8 Z" fill="#b91c1c" />',
        "</marker>",
        "</defs>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#f8fafc" />',
        '<text x="24" y="32" font-size="20" font-weight="700" fill="#111827" font-family="Arial, sans-serif">'
        "Whitworth quick-return: position, velocity, and acceleration at theta = 0, 45, 90 deg</text>",
    ]

    headers = ("Position diagram", "Velocity diagram", "Acceleration diagram")
    for row, result in enumerate(results):
        for col in range(3):
            add_panel_frame(parts, row, col)
            svg_panel_text(parts, row, col, 10, 20, headers[col], 12, "#111827")
            if col == 0:
                svg_panel_text(
                    parts,
                    row,
                    col,
                    10,
                    36,
                    f"theta={result.theta_deg:.0f} deg, phi={math.degrees(result.phi):.3f} deg",
                    10,
                    "#374151",
                )

        draw_mechanism_svg(parts, row, 0, result, opacity=1.0)
        draw_vector_panel(parts, row, 1, result, "velocity")
        draw_vector_panel(parts, row, 2, result, "acceleration")

        max_residual = max(abs(value) for value in result.residuals.values())
        svg_panel_text(parts, row, 2, 12, 39, f"theta_dot={result.theta_dot:.6f} rad/s", 9, "#111827")
        svg_panel_text(parts, row, 2, 12, 53, f"theta_ddot={result.theta_ddot:.6f} rad/s^2", 9, "#111827")
        svg_panel_text(parts, row, 2, 12, 67, f"max closure residual={max_residual:.3e}", 9, "#111827")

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