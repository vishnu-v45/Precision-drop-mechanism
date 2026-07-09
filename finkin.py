"""
Live kinematic analysis animation for the Whitworth quick-return mechanism.

This is the full animated version of the analysis:
  - mechanism motion for every crank position
  - output object center motion
  - live position, velocity, and acceleration vector-loop diagrams
  - live loop-closure residual checks
  - Position A/B/C buttons for exact 0, 45, and 90 degree output analysis

Run in the same Python environment you use for b.py:

    python kinematic_analysis_animation.py

Assumptions:
  - crank angular velocity omega2 = 1 rad/s
  - crank angular acceleration alpha2 = 0 rad/s^2
  - theta is the clockwise output disk angle used in b.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Wedge
from matplotlib.widgets import Button, TextBox


rcParams["toolbar"] = "None"


# ---------------------------------------------------------------------------
# Mechanism constants copied from b.py.
# ---------------------------------------------------------------------------
D_FIX = 60.0
R_CRANK = 30.0
L_ARM = 25.0
X_COLUMN = -35.0

DROP45 = 5.0
DROP90 = 15.0
SHAPE_SIZE = 50.0

OMEGA2 = 1.0
ALPHA2 = 0.0

N_FRAMES = 720
ANALYSIS_POSITIONS = (
    ("Position A", 0.0),
    ("Position B", 45.0),
    ("Position C", 90.0),
)

O2 = np.array([0.0, 0.0])
O4 = np.array([D_FIX, 0.0])


COLORS = {
    "fixed": "#4b5563",
    "crank": "#d1495b",
    "slot": "#d97706",
    "slider": "#059669",
    "disk": "#2563eb",
    "rod": "#7c3aed",
    "component": "#0891b2",
    "accel": "#b91c1c",
    "text": "#111827",
    "muted": "#6b7280",
}


@dataclass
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
    o5: np.ndarray
    l5: float
    a_c: float
    b_c: float


def cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def perp(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=float)


def unit(v: np.ndarray) -> np.ndarray:
    length = float(np.linalg.norm(v))
    if length <= 1e-12:
        raise ValueError("Cannot normalize a zero vector.")
    return v / length


def vec_text(v: np.ndarray) -> str:
    return f"({v[0]: .3f}, {v[1]: .3f})"


def quadratic_drop_coeffs(d45: float, d90: float) -> tuple[float, float]:
    b_c = (d90 - 2.0 * d45) / (8100.0 - 4050.0)
    a_c = (d45 - 2025.0 * b_c) / 45.0
    return float(a_c), float(b_c)


def solve_disk_drive(by_max: float, by_min: float, d90: float) -> tuple[float, float, np.ndarray, float]:
    """Find disk radius, body angle, O5, and L5 that close through the stroke."""
    r_p = float(np.clip(18.0 * (d90 / 15.0), 6.0, 45.0))
    beta_body = float(np.radians(150.0))

    p_top = np.array(
        [
            X_COLUMN + r_p * np.cos(beta_body),
            by_max + r_p * np.sin(beta_body),
        ],
        dtype=float,
    )
    p_bot = np.array(
        [
            X_COLUMN + r_p * np.cos(beta_body - np.pi / 2.0),
            by_min + r_p * np.sin(beta_body - np.pi / 2.0),
        ],
        dtype=float,
    )

    mid = 0.5 * (p_top + p_bot)
    chord = p_bot - p_top
    chord_perp = unit(perp(chord))
    by_samples = np.linspace(by_max, by_min, 361)

    def can_close(o5_candidate: np.ndarray, l5_candidate: float) -> bool:
        for cy in by_samples:
            dx = X_COLUMN - o5_candidate[0]
            dy = cy - o5_candidate[1]
            rc = float(np.hypot(dx, dy))
            k_val = (l5_candidate**2 - dx**2 - dy**2 - r_p**2) / (2.0 * r_p)
            if rc <= 1e-9 or abs(k_val) > rc + 1e-9:
                return False
        return True

    def angle_from_cy(cy: float, o5_candidate: np.ndarray, l5_candidate: float):
        dx = X_COLUMN - o5_candidate[0]
        dy = cy - o5_candidate[1]
        rc = float(np.hypot(dx, dy))
        if rc <= 1e-9:
            return None
        k_val = (l5_candidate**2 - dx**2 - dy**2 - r_p**2) / (2.0 * r_p)
        ratio = k_val / rc
        if ratio < -1.0 - 1e-9 or ratio > 1.0 + 1e-9:
            return None
        ratio = float(np.clip(ratio, -1.0, 1.0))
        alpha = np.arctan2(dy, dx) + np.arccos(ratio)
        return float(beta_body - alpha)

    def target_angle_is_reachable(theta: float, o5_candidate: np.ndarray, l5_candidate: float) -> bool:
        q = beta_body - theta
        pin_x = X_COLUMN + r_p * np.cos(q)
        dx = pin_x - o5_candidate[0]
        radicand = l5_candidate**2 - dx**2
        if radicand < -1e-9:
            return False
        root = float(np.sqrt(max(radicand, 0.0)))
        for sign in (1.0, -1.0):
            cy = float(o5_candidate[1] - r_p * np.sin(q) + sign * root)
            if by_min - 1e-7 <= cy <= by_max + 1e-7:
                theta_check = angle_from_cy(cy, o5_candidate, l5_candidate)
                if theta_check is not None and abs(theta_check - theta) <= 1e-5:
                    return True
        return False

    def analysis_targets_are_reachable(o5_candidate: np.ndarray, l5_candidate: float) -> bool:
        for theta_deg in (0.0, 45.0, 90.0):
            if not target_angle_is_reachable(np.radians(theta_deg), o5_candidate, l5_candidate):
                return False
        return True

    def branch_is_correct(o5_candidate: np.ndarray, l5_candidate: float) -> bool:
        angles = []
        for cy in (by_max, by_min):
            angle = angle_from_cy(cy, o5_candidate, l5_candidate)
            if angle is None:
                return False
            angles.append(float(np.degrees(angle)))
        return abs(angles[0]) <= 1e-4 and abs(angles[1] - 90.0) <= 1e-4

    base_off = max(1.0, abs(20.0 * (d90 / 15.0)))
    candidates = [-base_off, base_off]
    for scale in np.linspace(0.4, 4.0, 37):
        off = base_off * scale
        candidates.extend((-off, off))

    seen = set()
    unique_candidates = []
    for off in candidates:
        key = round(float(off), 9)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(off)

    for off in unique_candidates:
        o5_candidate = mid + off * chord_perp
        l5_candidate = float(np.linalg.norm(o5_candidate - p_top))
        if (
            can_close(o5_candidate, l5_candidate)
            and branch_is_correct(o5_candidate, l5_candidate)
            and analysis_targets_are_reachable(o5_candidate, l5_candidate)
        ):
            return r_p, beta_body, o5_candidate, l5_candidate

    raise ValueError("Disk drive cannot close across the full stroke for these drop settings.")


def base_kinematics(phi: float) -> dict[str, object]:
    """Whitworth crank, slotted link, yoke, and slider kinematics."""
    a_pos = np.array([R_CRANK * np.cos(phi), R_CRANK * np.sin(phi)], dtype=float)
    a_vel = OMEGA2 * perp(a_pos)
    a_acc = ALPHA2 * perp(a_pos) - OMEGA2**2 * a_pos

    slot = a_pos - O4
    rho = float(np.linalg.norm(slot))
    e_slot = unit(slot)
    n_slot = perp(e_slot)

    rho_dot = float(np.dot(slot, a_vel) / rho)
    rho_ddot = float((np.dot(a_vel, a_vel) + np.dot(slot, a_acc) - rho_dot**2) / rho)

    psi = float(np.arctan2(slot[1], slot[0]))
    psi_dot = cross2(slot, a_vel) / rho**2
    rho2_dot = 2.0 * float(np.dot(slot, a_vel))
    psi_ddot = (cross2(slot, a_acc) * rho**2 - cross2(slot, a_vel) * rho2_dot) / rho**4

    b_pos = O4 + L_ARM * e_slot
    b_vel = L_ARM * psi_dot * n_slot
    b_acc = L_ARM * (psi_ddot * n_slot - psi_dot**2 * e_slot)

    c_pos = np.array([X_COLUMN, b_pos[1]], dtype=float)
    c_vel = np.array([0.0, b_vel[1]], dtype=float)
    c_acc = np.array([0.0, b_acc[1]], dtype=float)

    a_vel_from_slot = rho_dot * e_slot + rho * psi_dot * n_slot
    a_acc_from_slot = (
        (rho_ddot - rho * psi_dot**2) * e_slot
        + (rho * psi_ddot + 2.0 * rho_dot * psi_dot) * n_slot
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
        "rho": rho,
        "rho_dot": rho_dot,
        "rho_ddot": rho_ddot,
        "psi": psi,
        "psi_dot": psi_dot,
        "psi_ddot": psi_ddot,
        "e_slot": e_slot,
        "n_slot": n_slot,
        "slot_v_residual": a_vel - a_vel_from_slot,
        "slot_a_residual": a_acc - a_acc_from_slot,
    }


def compute_mechanism() -> Mechanism:
    """Compute fixed geometry and O5-P disk-drive closure."""
    if abs(R_CRANK / D_FIX) <= 1.0:
        phi_start = float(np.arccos(R_CRANK / D_FIX))
        phi_bottom = float(2.0 * np.pi - phi_start)
    else:
        phis = np.linspace(0.0, 2.0 * np.pi, 7200, endpoint=False)
        by_values = np.array([base_kinematics(phi)["B"][1] for phi in phis])
        phi_start = float(phis[int(np.argmax(by_values))])
        phi_bottom = float(phis[int(np.argmin(by_values))])

    top = base_kinematics(phi_start)
    bottom = base_kinematics(phi_bottom)
    by_max = float(top["B"][1])
    by_min = float(bottom["B"][1])

    fwd_arc = float((phi_bottom - phi_start) % (2.0 * np.pi))
    ret_arc = float(2.0 * np.pi - fwd_arc)
    qr_ratio = float(fwd_arc / ret_arc)

    r_p, beta_body, o5, l5 = solve_disk_drive(by_max, by_min, DROP90)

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
    """Output angle theta from slider height, preserving the b.py assembly branch."""
    dx = X_COLUMN - mech.o5[0]
    dy = cy - mech.o5[1]
    rc = float(np.hypot(dx, dy))
    k_val = (mech.l5**2 - dx**2 - dy**2 - mech.r_p**2) / (2.0 * mech.r_p)
    ratio = k_val / rc
    if ratio < -1.0 - 1e-9 or ratio > 1.0 + 1e-9:
        raise ValueError("Disk loop cannot close for current slider height.")
    ratio = float(np.clip(ratio, -1.0, 1.0))
    alpha = np.arctan2(dy, dx) + np.arccos(ratio)
    return float(mech.beta_body - alpha)


def drop_values(theta: float, theta_dot: float, theta_ddot: float, mech: Mechanism) -> tuple[float, float, float]:
    theta_deg = float(np.degrees(theta))
    rad_to_deg = 180.0 / np.pi
    drop = mech.a_c * theta_deg + mech.b_c * theta_deg**2
    ddrop_dtheta = (mech.a_c + 2.0 * mech.b_c * theta_deg) * rad_to_deg
    d2drop_dtheta2 = 2.0 * mech.b_c * rad_to_deg**2
    drop_dot = ddrop_dtheta * theta_dot
    drop_ddot = ddrop_dtheta * theta_ddot + d2drop_dtheta2 * theta_dot**2
    return float(drop), float(drop_dot), float(drop_ddot)


def cy_for_theta(theta: float, mech: Mechanism) -> float:
    """Slider height that closes the disk-drive loop at a requested output angle."""
    if abs(theta) <= 1e-12:
        return mech.by_max
    if abs(theta - np.pi / 2.0) <= 1e-12:
        return mech.by_min

    q = mech.beta_body - theta
    pin_x = X_COLUMN + mech.r_p * np.cos(q)
    dx = pin_x - mech.o5[0]
    radicand = mech.l5**2 - dx**2
    if radicand < -1e-9:
        raise ValueError(f"No real slider height for theta={np.degrees(theta):.3f} deg.")

    root = float(np.sqrt(max(radicand, 0.0)))
    candidates = []
    for sign in (1.0, -1.0):
        cy = float(mech.o5[1] - mech.r_p * np.sin(q) + sign * root)
        if mech.by_min - 1e-7 <= cy <= mech.by_max + 1e-7:
            theta_check = disk_angle_from_cy(cy, mech)
            candidates.append((abs(theta_check - theta), cy))

    if not candidates:
        raise ValueError(f"No slider-height root inside stroke for theta={np.degrees(theta):.3f} deg.")

    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def phi_for_cy_forward(cy: float, mech: Mechanism) -> float:
    """Forward-stroke crank angle for a requested slider height."""
    if abs(cy - mech.by_max) <= 1e-10:
        return mech.phi_start
    if abs(cy - mech.by_min) <= 1e-10:
        return mech.phi_bottom

    lo = mech.phi_start
    hi = mech.phi_bottom

    def residual(phi: float) -> float:
        return float(base_kinematics(phi)["B"][1] - cy)

    for _ in range(90):
        mid = 0.5 * (lo + hi)
        value = residual(mid)
        if abs(value) <= 1e-12:
            return mid
        if value > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def phi_for_output_theta(theta_deg: float, mech: Mechanism) -> float:
    """Exact forward-stroke crank angle for analysis Position A/B/C."""
    theta = float(np.radians(theta_deg))
    return phi_for_cy_forward(cy_for_theta(theta, mech), mech)


def nearest_phi_index(phi_seq: np.ndarray, phi: float) -> int:
    """Nearest wrapped angle index in the animation sequence."""
    wrapped_error = np.arctan2(np.sin(phi_seq - phi), np.cos(phi_seq - phi))
    return int(np.argmin(np.abs(wrapped_error)))


def analyze_phi(phi: float, mech: Mechanism) -> dict[str, object]:
    """Complete position, velocity, acceleration, and loop residuals for one phi."""
    base = base_kinematics(phi)
    c_pos = np.asarray(base["C"])
    c_vel = np.asarray(base["vC"])
    c_acc = np.asarray(base["aC"])

    theta = disk_angle_from_cy(c_pos[1], mech)
    q = mech.beta_body - theta
    e_disk = np.array([np.cos(q), np.sin(q)], dtype=float)
    n_disk = perp(e_disk)

    p_pos = c_pos + mech.r_p * e_disk
    rod = p_pos - mech.o5
    denom = mech.r_p * float(np.dot(rod, n_disk))
    theta_dot = float(np.dot(rod, c_vel) / denom)
    p_vel = c_vel - mech.r_p * theta_dot * n_disk

    theta_ddot = float(
        (np.dot(p_vel, p_vel) + np.dot(rod, c_acc) - mech.r_p * theta_dot**2 * np.dot(rod, e_disk))
        / denom
    )
    p_acc = c_acc - mech.r_p * theta_ddot * n_disk - mech.r_p * theta_dot**2 * e_disk

    rod_omega = cross2(rod, p_vel) / mech.l5**2
    rod_alpha = cross2(rod, p_acc) / mech.l5**2
    rod_vel_from_o5 = rod_omega * perp(rod)
    rod_acc_from_o5 = rod_alpha * perp(rod) - rod_omega**2 * rod

    drop, drop_dot, drop_ddot = drop_values(theta, theta_dot, theta_ddot, mech)

    positions = {
        "O2": O2,
        "O4": O4,
        "O5": mech.o5,
        "A": np.asarray(base["A"]),
        "B": np.asarray(base["B"]),
        "C": c_pos,
        "P": p_pos,
        "G_arc_mech": c_pos.copy(),
        "G_arc_output": np.array([0.0, -drop], dtype=float),
    }
    velocities = {
        "O2": np.zeros(2),
        "O4": np.zeros(2),
        "O5": np.zeros(2),
        "A": np.asarray(base["vA"]),
        "B": np.asarray(base["vB"]),
        "C": c_vel,
        "P": p_vel,
        "G_arc_mech": c_vel.copy(),
        "G_arc_output": np.array([0.0, -drop_dot], dtype=float),
    }
    accelerations = {
        "O2": np.zeros(2),
        "O4": np.zeros(2),
        "O5": np.zeros(2),
        "A": np.asarray(base["aA"]),
        "B": np.asarray(base["aB"]),
        "C": c_acc,
        "P": p_acc,
        "G_arc_mech": c_acc.copy(),
        "G_arc_output": np.array([0.0, -drop_ddot], dtype=float),
    }

    residuals = {
        "slot_v": float(np.linalg.norm(base["slot_v_residual"])),
        "slot_a": float(np.linalg.norm(base["slot_a_residual"])),
        "yoke_y": float(c_pos[1] - positions["B"][1]),
        "rod_pos": float(np.linalg.norm(rod) - mech.l5),
        "rod_v_radial": float(np.dot(rod, p_vel) / mech.l5),
        "rod_a_radial": float((np.dot(rod, p_acc) + np.dot(p_vel, p_vel)) / mech.l5),
        "rod_v_vector": float(np.linalg.norm(p_vel - rod_vel_from_o5)),
        "rod_a_vector": float(np.linalg.norm(p_acc - rod_acc_from_o5)),
    }

    phi_rel = (phi - mech.phi_start) % (2.0 * np.pi)
    phase = "FORWARD" if phi_rel <= mech.fwd_arc else "RETURN"

    return {
        "phi": phi,
        "theta": theta,
        "theta_dot": theta_dot,
        "theta_ddot": theta_ddot,
        "drop": drop,
        "drop_dot": drop_dot,
        "drop_ddot": drop_ddot,
        "rod_omega": rod_omega,
        "rod_alpha": rod_alpha,
        "phase": phase,
        "base": base,
        "positions": positions,
        "velocities": velocities,
        "accelerations": accelerations,
        "residuals": residuals,
    }


def shape_patch(center: np.ndarray, radius: float, theta_deg: float, alpha: float = 0.45) -> Wedge:
    return Wedge(
        center,
        radius,
        90.0 - theta_deg,
        360.0 - theta_deg,
        facecolor="#add8e6",
        edgecolor="#2a6496",
        lw=1.4,
        alpha=alpha,
    )


def vector_loops(result: dict[str, object]) -> dict[str, list[tuple[str, str, list[tuple[str, np.ndarray, str]], str]]]:
    base = result["base"]
    positions = result["positions"]
    velocities = result["velocities"]
    accelerations = result["accelerations"]

    p = positions
    v = velocities
    a = accelerations

    rho = float(base["rho"])
    rho_dot = float(base["rho_dot"])
    rho_ddot = float(base["rho_ddot"])
    psi_dot = float(base["psi_dot"])
    psi_ddot = float(base["psi_ddot"])
    e_slot = np.asarray(base["e_slot"])
    n_slot = np.asarray(base["n_slot"])

    position = [
        (
            "Whitworth position loop",
            "O2O4 + O4A + AO2 = 0",
            [
                ("O2O4", O4.copy(), "fixed"),
                ("O4A", p["A"] - O4, "slot"),
                ("AO2", -p["A"], "crank"),
            ],
            "mm",
        ),
        (
            "Disk-drive position loop",
            "O5C + CP + PO5 = 0",
            [
                ("O5C", p["C"] - p["O5"], "slider"),
                ("CP", p["P"] - p["C"], "disk"),
                ("PO5", p["O5"] - p["P"], "rod"),
            ],
            "mm",
        ),
    ]

    velocity = [
        (
            "Slot velocity loop",
            "rho_dot e + rho psi_dot n - vA = 0",
            [
                ("v_rel", rho_dot * e_slot, "component"),
                ("v_rot", rho * psi_dot * n_slot, "slot"),
                ("-vA", -v["A"], "crank"),
            ],
            "mm/s",
        ),
        (
            "Disk velocity loop",
            "vC + vP/C - vP/O5 = 0",
            [
                ("vC=vG", v["C"], "slider"),
                ("vP/C", v["P"] - v["C"], "disk"),
                ("-vP", -v["P"], "rod"),
            ],
            "mm/s",
        ),
    ]

    acceleration = [
        (
            "Slot acceleration loop",
            "a_rel + a_tan/cor - aA = 0",
            [
                ("a_rel", (rho_ddot - rho * psi_dot**2) * e_slot, "component"),
                ("a_rot", (rho * psi_ddot + 2.0 * rho_dot * psi_dot) * n_slot, "slot"),
                ("-aA", -a["A"], "accel"),
            ],
            "mm/s^2",
        ),
        (
            "Disk acceleration loop",
            "aC + aP/C - aP/O5 = 0",
            [
                ("aC=aG", a["C"], "slider"),
                ("aP/C", a["P"] - a["C"], "disk"),
                ("-aP", -a["P"], "rod"),
            ],
            "mm/s^2",
        ),
    ]

    return {"position": position, "velocity": velocity, "acceleration": acceleration}


def fit_loop_points(vectors: list[tuple[str, np.ndarray, str]], box: tuple[float, float, float, float]) -> tuple[list[np.ndarray], float]:
    points = [np.array([0.0, 0.0])]
    current = np.array([0.0, 0.0])
    for _, vector, _ in vectors:
        current = current + vector
        points.append(current.copy())

    pts = np.array(points)
    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-9)

    bx, by, bw, bh = box
    scale = 0.76 * min(bw / span[0], bh / span[1])
    center_data = 0.5 * (min_xy + max_xy)
    center_box = np.array([bx + 0.5 * bw, by + 0.5 * bh])

    mapped = []
    for point in points:
        mapped.append(center_box + np.array([point[0] - center_data[0], -(point[1] - center_data[1])]) * scale)
    return mapped, scale


def draw_closure_loop(
    ax: plt.Axes,
    box: tuple[float, float, float, float],
    title: str,
    equation: str,
    vectors: list[tuple[str, np.ndarray, str]],
    units: str,
) -> None:
    bx, by, bw, bh = box
    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor="#f9fafb", edgecolor="#e5e7eb", lw=1.0))
    ax.text(bx, by + bh + 0.085, title, fontsize=9.0, color=COLORS["text"], weight="bold")
    ax.text(bx, by + bh + 0.055, equation, fontsize=7.4, color=COLORS["muted"])

    mapped, _ = fit_loop_points(vectors, box)
    residual = np.sum([vector for _, vector, _ in vectors], axis=0)
    residual_mag = float(np.linalg.norm(residual))

    xs = [pt[0] for pt in mapped]
    ys = [pt[1] for pt in mapped]
    ax.plot(xs, ys, color="#d1d5db", lw=1.0, ls="--")

    for index, (label, _, color_key) in enumerate(vectors):
        start = mapped[index]
        end = mapped[index + 1]
        color = COLORS[color_key]
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", color=color, lw=2.0, shrinkA=0, shrinkB=0),
        )
        mid = 0.5 * (start + end)
        direction = end - start
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm > 1e-12:
            normal = np.array([-direction[1], direction[0]]) / direction_norm
        else:
            normal = np.array([0.0, 1.0])
        label_pos = mid + normal * (0.025 if index % 2 == 0 else -0.025)
        label_pos[0] = float(np.clip(label_pos[0], bx + 0.018, bx + bw - 0.085))
        label_pos[1] = float(np.clip(label_pos[1], by + 0.020, by + bh - 0.020))
        ax.text(
            label_pos[0],
            label_pos[1],
            label,
            fontsize=6.8,
            color=color,
            bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.86),
            clip_on=True,
        )

    ax.plot(mapped[0][0], mapped[0][1], "o", ms=4.0, color="#111827")
    ax.plot(mapped[-1][0], mapped[-1][1], "o", ms=4.0, mfc="white", mec="#111827")
    ax.annotate(
        "",
        xy=mapped[0],
        xytext=mapped[-1],
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.0, linestyle="--", shrinkA=0, shrinkB=0),
    )
    ax.text(bx, by - 0.032, f"residual = {residual_mag:.3e} {units}", fontsize=7.0, color=COLORS["text"])


def draw_loop_panel(ax: plt.Axes, title: str, loops: list[tuple[str, str, list[tuple[str, np.ndarray, str]], str]]) -> None:
    ax.clear()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold", color=COLORS["text"], pad=8)

    draw_closure_loop(ax, (0.07, 0.520, 0.86, 0.235), *loops[0])
    draw_closure_loop(ax, (0.07, 0.070, 0.86, 0.235), *loops[1])


def draw_motion_arrows(ax: plt.Axes, positions: dict[str, np.ndarray], values: dict[str, np.ndarray], color: str, label: str) -> None:
    names = ["A", "B", "C", "P"]
    max_mag = max(float(np.linalg.norm(values[name])) for name in names)
    scale = 16.0 / max_mag if max_mag > 1e-12 else 1.0
    for name in names:
        start = positions[name]
        end = start + scale * values[name]
        if np.linalg.norm(values[name]) <= 1e-12:
            continue
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="->", lw=1.25, color=color, alpha=0.9),
        )
    ax.text(0.02, 0.03 if label == "v" else 0.08, f"{label}-arrow scale x {scale:.3f}", transform=ax.transAxes, fontsize=7, color=color)


def draw_mechanism(ax: plt.Axes, result: dict[str, object], mech: Mechanism) -> None:
    ax.clear()
    p = result["positions"]
    v = result["velocities"]
    a = result["accelerations"]
    theta_deg = float(np.degrees(result["theta"]))

    ax.set_facecolor("#fbfdff")
    ax.set_aspect("equal")
    ax.set_xlim(-90, 125)
    ax.set_ylim(-62, 62)
    ax.grid(True, color="#e5e7eb", lw=0.6, ls="--")
    ax.set_title("Mechanism with live joint v/a", fontsize=11, fontweight="bold")

    ax.plot([O2[0], p["A"][0]], [O2[1], p["A"][1]], color=COLORS["crank"], lw=3.0, label="O2-A")
    ax.plot([O4[0], p["A"][0]], [O4[1], p["A"][1]], color=COLORS["slot"], lw=1.5, alpha=0.55, label="slot line")
    ax.plot([O4[0], p["B"][0]], [O4[1], p["B"][1]], color=COLORS["slot"], lw=5.0, alpha=0.50, label="O4-B")
    ax.plot([p["B"][0], p["C"][0]], [p["B"][1], p["C"][1]], color=COLORS["slider"], lw=2.5, label="B-C")
    ax.plot([p["C"][0], p["P"][0]], [p["C"][1], p["P"][1]], color=COLORS["disk"], lw=2.0, label="C-P")
    ax.plot([p["O5"][0], p["P"][0]], [p["O5"][1], p["P"][1]], color=COLORS["rod"], lw=2.5, label="O5-P")
    ax.plot([X_COLUMN, X_COLUMN], [-60, 60], color="#334155", lw=2.0, alpha=0.45)

    ax.add_patch(shape_patch(p["C"], SHAPE_SIZE * 0.20, theta_deg, alpha=0.35))

    labels = [
        ("O2", O2, COLORS["crank"], (-22, -12)),
        ("O4", O4, COLORS["crank"], (8, -14)),
        ("O5", p["O5"], COLORS["rod"], (-26, -14)),
        ("A", p["A"], "#06d6a0", (8, 8)),
        ("B", p["B"], COLORS["slot"], (8, -15)),
        ("C/G", p["C"], COLORS["slider"], (9, 8)),
        ("P", p["P"], "#f77f00", (9, 8)),
    ]
    for name, point, color, offset in labels:
        ax.plot(point[0], point[1], "o", color=color, ms=5.5)
        ax.annotate(
            name,
            xy=point,
            xytext=offset,
            textcoords="offset points",
            color=color,
            fontsize=8,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.78),
            clip_on=True,
        )

    draw_motion_arrows(ax, p, v, "#1d4ed8", "v")
    draw_motion_arrows(ax, p, a, "#b91c1c", "a")

    ax.text(
        0.02,
        0.94,
        f"phi={np.degrees(result['phi']):7.2f} deg   theta={theta_deg:6.2f} deg   {result['phase']}",
        transform=ax.transAxes,
        fontsize=8.5,
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d1d5db", alpha=0.9),
    )


def draw_output_object(ax: plt.Axes, result: dict[str, object]) -> None:
    ax.clear()
    theta_deg = float(np.degrees(result["theta"]))
    drop = float(result["drop"])
    g = result["positions"]["G_arc_output"]
    vg = result["velocities"]["G_arc_output"]
    ag = result["accelerations"]["G_arc_output"]

    ax.set_facecolor("#fbfdff")
    ax.set_aspect("equal")
    ax.set_xlim(-45, 45)
    ax.set_ylim(-22, 10)
    ax.grid(True, color="#e5e7eb", lw=0.6, ls="--")
    ax.set_title("Output object arc-center G", fontsize=11, fontweight="bold")

    for y, label, color in [(0.0, "Position A", "#16a34a"), (-DROP45, "Position B", "#d97706"), (-DROP90, "Position C", "#dc2626")]:
        ax.axhline(y, color=color, lw=1.0, ls=":")
        ax.text(
            23,
            y + 0.35,
            label,
            fontsize=7.6,
            color=color,
            bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.82),
        )

    ax.add_patch(shape_patch(g, SHAPE_SIZE * 0.22, theta_deg, alpha=0.45))
    ax.plot(g[0], g[1], "o", color=COLORS["slider"], ms=6.0)
    ax.text(
        g[0] + 2,
        g[1] + 1,
        "G",
        color=COLORS["slider"],
        fontsize=9,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.80),
    )

    v_scale = 8.0 / max(float(np.linalg.norm(vg)), 1e-12)
    a_scale = 8.0 / max(float(np.linalg.norm(ag)), 1e-12)
    if np.linalg.norm(vg) > 1e-12:
        ax.annotate("", xy=g + v_scale * vg, xytext=g, arrowprops=dict(arrowstyle="->", lw=1.6, color="#1d4ed8"))
    if np.linalg.norm(ag) > 1e-12:
        ax.annotate("", xy=g + a_scale * ag, xytext=g, arrowprops=dict(arrowstyle="->", lw=1.6, color="#b91c1c"))

    ax.text(0.02, 0.08, f"drop={drop:.3f} mm", transform=ax.transAxes, fontsize=9, color=COLORS["text"])


def draw_info(ax: plt.Axes, result: dict[str, object], mech: Mechanism) -> None:
    ax.clear()
    ax.axis("off")
    residuals = result["residuals"]
    max_res = max(abs(value) for value in residuals.values())
    positions = result["positions"]
    velocities = result["velocities"]
    accelerations = result["accelerations"]

    left_lines = [
        "Live numerical check",
        "",
        f"phi        : {np.degrees(result['phi']):9.4f} deg",
        f"theta      : {np.degrees(result['theta']):9.4f} deg",
        f"theta_dot  : {result['theta_dot']:9.5f} rad/s",
        f"theta_ddot : {result['theta_ddot']:9.5f} rad/s^2",
        f"drop       : {result['drop']:9.5f} mm",
        f"phase      : {result['phase']}",
        "",
        "Arc center G",
        f"G pos      : {vec_text(positions['G_arc_output'])} mm",
        f"G vel      : {vec_text(velocities['G_arc_output'])} mm/s",
        f"G acc      : {vec_text(accelerations['G_arc_output'])} mm/s^2",
    ]

    right_lines = [
        "Loop residuals",
        f"slot v     : {residuals['slot_v']:.3e}",
        f"slot a     : {residuals['slot_a']:.3e}",
        f"rod pos    : {residuals['rod_pos']:.3e} mm",
        f"rod v rad  : {residuals['rod_v_radial']:.3e} mm/s",
        f"rod a rad  : {residuals['rod_a_radial']:.3e} mm/s^2",
        f"rod v vec  : {residuals['rod_v_vector']:.3e}",
        f"rod a vec  : {residuals['rod_a_vector']:.3e}",
        f"max shown  : {max_res:.3e}",
        "",
        "Lengths / inputs",
        f"O2-O4      : {D_FIX:.3f} mm",
        f"O2-A       : {R_CRANK:.3f} mm",
        f"O4-B       : {L_ARM:.3f} mm",
        f"C-P        : {mech.r_p:.3f} mm",
        f"O5-P       : {mech.l5:.3f} mm",
        f"QR ratio   : {mech.qr_ratio:.3f}:1",
        f"drop@45    : {DROP45:.3f} mm",
        f"drop@90    : {DROP90:.3f} mm",
        f"shape R    : {SHAPE_SIZE:.3f} mm",
    ]

    ax.text(
        0.02,
        0.98,
        "\n".join(left_lines),
        transform=ax.transAxes,
        va="top",
        family="monospace",
        fontsize=7.3,
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#d1d5db", alpha=0.95),
    )
    ax.text(
        0.53,
        0.98,
        "\n".join(right_lines),
        transform=ax.transAxes,
        va="top",
        family="monospace",
        fontsize=7.1,
        color=COLORS["text"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#d1d5db", alpha=0.95),
    )


def build_animation() -> tuple[plt.Figure, FuncAnimation]:
    mech = compute_mechanism()
    phi_seq = np.array([(mech.phi_start + 2.0 * np.pi * i / N_FRAMES) % (2.0 * np.pi) for i in range(N_FRAMES)])
    target_phis = {name: phi_for_output_theta(theta_deg, mech) for name, theta_deg in ANALYSIS_POSITIONS}
    state = {"index": 0, "paused": False, "speed": 1, "manual_phi": None, "selected_position": None}

    fig = plt.figure(figsize=(18, 10), facecolor="#f8fafc")
    fig.suptitle(
        "Whitworth Quick-Return: Live Position, Velocity, and Acceleration Closure Analysis",
        fontsize=14,
        fontweight="bold",
        color=COLORS["text"],
        y=0.975,
    )

    gs = fig.add_gridspec(
        2,
        3,
        left=0.04,
        right=0.985,
        bottom=0.12,
        top=0.925,
        wspace=0.20,
        hspace=0.28,
    )
    ax_mech = fig.add_subplot(gs[0, 0])
    ax_output = fig.add_subplot(gs[1, 0])
    ax_pos = fig.add_subplot(gs[0, 1])
    ax_vel = fig.add_subplot(gs[1, 1])
    ax_acc = fig.add_subplot(gs[0, 2])
    ax_info = fig.add_subplot(gs[1, 2])

    ax_pause = fig.add_axes([0.035, 0.035, 0.070, 0.045])
    ax_speed = fig.add_axes([0.113, 0.035, 0.060, 0.045])
    ax_pos_a = fig.add_axes([0.190, 0.035, 0.095, 0.045])
    ax_pos_b = fig.add_axes([0.295, 0.035, 0.095, 0.045])
    ax_pos_c = fig.add_axes([0.400, 0.035, 0.095, 0.045])
    ax_d45 = fig.add_axes([0.575, 0.035, 0.060, 0.045])
    ax_d90 = fig.add_axes([0.685, 0.035, 0.060, 0.045])
    ax_radius = fig.add_axes([0.795, 0.035, 0.060, 0.045])
    ax_apply = fig.add_axes([0.895, 0.035, 0.070, 0.045])
    btn_pause = Button(ax_pause, "Pause", color="#e5e7eb", hovercolor="#d1d5db")
    btn_speed = Button(ax_speed, "1x", color="#e5e7eb", hovercolor="#d1d5db")
    btn_pos_a = Button(ax_pos_a, "Position A", color="#dcfce7", hovercolor="#bbf7d0")
    btn_pos_b = Button(ax_pos_b, "Position B", color="#ffedd5", hovercolor="#fed7aa")
    btn_pos_c = Button(ax_pos_c, "Position C", color="#fee2e2", hovercolor="#fecaca")
    tb_d45 = TextBox(ax_d45, "d45", initial=f"{DROP45:g}", color="#ffffff")
    tb_d90 = TextBox(ax_d90, "d90", initial=f"{DROP90:g}", color="#ffffff")
    tb_radius = TextBox(ax_radius, "R", initial=f"{SHAPE_SIZE:g}", color="#ffffff")
    btn_apply = Button(ax_apply, "Apply", color="#dbeafe", hovercolor="#bfdbfe")
    status_txt = fig.text(0.575, 0.091, "", fontsize=7.5, color=COLORS["muted"], ha="left")

    def redraw(phi: float) -> None:
        result = analyze_phi(phi, mech)
        loops = vector_loops(result)
        draw_mechanism(ax_mech, result, mech)
        draw_output_object(ax_output, result)
        draw_loop_panel(ax_pos, "Position closure loops", loops["position"])
        draw_loop_panel(ax_vel, "Velocity closure loops", loops["velocity"])
        draw_loop_panel(ax_acc, "Acceleration closure loops", loops["acceleration"])
        draw_info(ax_info, result, mech)

    def update(_frame: int):
        phi = state["manual_phi"] if state["manual_phi"] is not None else phi_seq[state["index"]]
        redraw(phi)
        if not state["paused"]:
            state["index"] = (state["index"] + state["speed"]) % N_FRAMES
            state["manual_phi"] = None
            state["selected_position"] = None
        return []

    def toggle_pause(_event):
        state["paused"] = not state["paused"]
        if not state["paused"]:
            state["manual_phi"] = None
            state["selected_position"] = None
        btn_pause.label.set_text("Play" if state["paused"] else "Pause")

    def cycle_speed(_event):
        state["speed"] = {1: 2, 2: 4, 4: 1}[state["speed"]]
        btn_speed.label.set_text(f"{state['speed']}x")

    def jump_to_position(name: str):
        exact_phi = target_phis[name]
        state["index"] = nearest_phi_index(phi_seq, exact_phi)
        state["manual_phi"] = exact_phi
        state["selected_position"] = name
        state["paused"] = True
        btn_pause.label.set_text("Play")
        status_txt.set_text(f"{name} selected")
        redraw(exact_phi)
        fig.canvas.draw_idle()

    def make_jump_handler(name: str):
        def handler(_event):
            jump_to_position(name)

        return handler

    def mark_pending(_text=None) -> None:
        status_txt.set_text("Pending changes - click Apply")
        fig.canvas.draw_idle()

    def apply_changes(_event) -> None:
        nonlocal mech, phi_seq, target_phis
        global DROP45, DROP90, SHAPE_SIZE

        old_values = (DROP45, DROP90, SHAPE_SIZE, mech, phi_seq, target_phis)
        try:
            new_d45 = float(tb_d45.text)
            new_d90 = float(tb_d90.text)
            new_radius = float(tb_radius.text)
            if new_d45 < 0.0:
                raise ValueError("drop@45 must be >= 0")
            if new_d90 <= new_d45:
                raise ValueError("drop@90 must be greater than drop@45")
            if new_radius <= 0.0:
                raise ValueError("shape radius must be positive")

            DROP45 = new_d45
            DROP90 = new_d90
            SHAPE_SIZE = new_radius
            mech = compute_mechanism()
            phi_seq = np.array([(mech.phi_start + 2.0 * np.pi * i / N_FRAMES) % (2.0 * np.pi) for i in range(N_FRAMES)])
            target_phis = {name: phi_for_output_theta(theta_deg, mech) for name, theta_deg in ANALYSIS_POSITIONS}

            selected = state["selected_position"]
            if selected in target_phis:
                exact_phi = target_phis[selected]
            else:
                exact_phi = phi_seq[state["index"]]
            state["index"] = nearest_phi_index(phi_seq, exact_phi)
            state["manual_phi"] = exact_phi if state["paused"] or selected in target_phis else None
            redraw(exact_phi)
            status_txt.set_text("Applied - analysis recomputed")
            fig.canvas.draw_idle()
        except Exception as exc:
            DROP45, DROP90, SHAPE_SIZE, mech, phi_seq, target_phis = old_values
            status_txt.set_text(f"Invalid input: {exc}")
            fig.canvas.draw_idle()

    btn_pause.on_clicked(toggle_pause)
    btn_speed.on_clicked(cycle_speed)
    btn_pos_a.on_clicked(make_jump_handler("Position A"))
    btn_pos_b.on_clicked(make_jump_handler("Position B"))
    btn_pos_c.on_clicked(make_jump_handler("Position C"))
    tb_d45.on_submit(mark_pending)
    tb_d90.on_submit(mark_pending)
    tb_radius.on_submit(mark_pending)
    btn_apply.on_clicked(apply_changes)
    fig._kinematic_controls = [
        btn_pause,
        btn_speed,
        btn_pos_a,
        btn_pos_b,
        btn_pos_c,
        tb_d45,
        tb_d90,
        tb_radius,
        btn_apply,
    ]

    redraw(phi_seq[0])
    ani = FuncAnimation(fig, update, frames=N_FRAMES, interval=30, blit=False, repeat=True)
    return fig, ani


def main() -> None:
    fig, ani = build_animation()
    # Keep references alive while the Matplotlib window is open.
    _ = (fig, ani)
    plt.show()


if __name__ == "__main__":
    main()