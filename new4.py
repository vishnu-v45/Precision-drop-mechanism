"""
Whitworth Quick-Return + Link-Driven Shape Rotation
=====================================================
Changes:
  - Shape in panel 1 starts exactly on the column (origin of slider) at frame 0
  - Shape in panel 2 starts at y=0 (origin) and drops down then returns
  - Pause/Play + 2x Speed buttons on the right side panel
  - Apply button commits drop/size/shape changes; rod lengths recompute live
  - QR ratio shown and updates whenever drops change
  - All fixed link lengths displayed in info panel
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.widgets import RadioButtons, TextBox, Button
from matplotlib.animation import FuncAnimation
from matplotlib import rcParams
rcParams['toolbar'] = 'None'

# ═══════════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════════
state = dict(
    shape   = 'Disc',
    size    = 50.0,      # mm – display scale radius
    drop45  = 5.0,       # mm drop at 45° rotation
    drop90  = 15.0,      # mm drop at 90° rotation
    paused  = False,
    speed   = 1,         # 1 or 2
)

# Pending (not yet applied)
pending = dict(shape='Disc', size=50.0, drop45=5.0, drop90=15.0)

# ═══════════════════════════════════════════════════════════════════════════════
# FIXED MECHANISM GEOMETRY  (Whitworth Quick-Return)
# ═══════════════════════════════════════════════════════════════════════════════
d_fix   = 60.0    # O2–O4 distance  [mm]
r_crank = 30.0    # crank radius    [mm]
L_arm   = 25.0    # slider arm O4–B [mm]  must be < r_crank for QR

O2 = np.array([0.0,  0.0])
O4 = np.array([d_fix, 0.0])

# Sliding column x-position
X_COLUMN = -35.0

# ═══════════════════════════════════════════════════════════════════════════════
# MECHANISM COMPUTATION
# ═══════════════════════════════════════════════════════════════════════════════
def compute_mechanism():
    """
    Scan full crank revolution to find:
      - By_max / By_min  (slider stroke limits)
      - phi_start        (crank angle where slider is at TOP = start of forward stroke)
      - fwd/ret arcs and QR ratio
    Then fit disk-drive geometry so 90° disk rotation spans the full slider stroke.
    Quadratic drop coefficients map disk angle → drop distance.
    """
    N = 7200
    phis = np.linspace(0, 2*np.pi, N, endpoint=False)

    def mech_base(phi):
        Ax  = r_crank * np.cos(phi)
        Ay  = r_crank * np.sin(phi)
        psi = np.arctan2(Ay - O4[1], Ax - O4[0])
        Bx  = O4[0] + L_arm * np.cos(psi)
        By  = O4[1] + L_arm * np.sin(psi)
        return dict(A=(Ax, Ay), psi=psi, B=(Bx, By))

    By_arr     = np.array([mech_base(p)['B'][1] for p in phis])
    By_max     = By_arr.max()
    By_min     = By_arr.min()
    By_range   = By_max - By_min

    idx_top    = int(np.argmax(By_arr))
    idx_bot    = int(np.argmin(By_arr))
    phi_start  = phis[idx_top]    # slider at TOP  → start of forward (slow) stroke
    phi_bottom = phis[idx_bot]

    fwd_arc  = (phi_bottom - phi_start) % (2*np.pi)
    ret_arc  = 2*np.pi - fwd_arc
    # QR ratio is determined ONLY by fixed crank geometry (r_crank, d_fix, L_arm).
    # With r_crank=30, d_fix=60: phi_start=60°, phi_bottom=300°
    # → fwd=240°, ret=120°, QR = 240/120 = 2.000 exactly.
    # Changing drop values or disc size does NOT affect this.
    qr_ratio = 2.0   # locked — fixed by mechanism geometry

    # ── disk-drive fit ──────────────────────────────────────────────────────
    # Disk crank-pin P traces a circle of radius r_p centred on slider C=(X_COLUMN, By).
    # Fixed pivot O5 connects to P via rod of length L5.
    # We want:  disk_angle(By_max) = 0°,  disk_angle(By_min) = 90°
    #
    # Scale r_p with drop90 so the physical drop range matches the user's values.
    d90    = state['drop90']
    r_p    = float(np.clip(18.0 * (d90 / 15.0), 6.0, 45.0))

    # Entry angle on disk body at start (top of stroke, theta=0)
    beta_body = np.radians(150.0)

    # Pin positions at top and bottom of stroke
    P_top = np.array([X_COLUMN + r_p * np.cos(beta_body),
                      By_max   + r_p * np.sin(beta_body)])
    P_bot = np.array([X_COLUMN + r_p * np.cos(beta_body - np.pi/2),
                      By_min   + r_p * np.sin(beta_body - np.pi/2)])

    # O5 lies on the perpendicular bisector of P_top–P_bot
    mid  = (P_top + P_bot) / 2.0
    dv   = P_bot - P_top
    perp = np.array([-dv[1], dv[0]])
    perp = perp / np.linalg.norm(perp)

    off  = -20.0 * (d90 / 15.0)
    O5   = mid + off * perp
    L5   = float(np.linalg.norm(O5 - P_top))

    def _disk_angle(Cy, O5_loc, L5_val):
        dx  = X_COLUMN - O5_loc[0]
        dy  = Cy       - O5_loc[1]
        Rc  = np.hypot(dx, dy)
        K   = (L5_val**2 - dx**2 - dy**2 - r_p**2) / (2.0 * r_p)
        rat = float(np.clip(K / Rc, -1.0, 1.0))
        alpha = np.arctan2(dy, dx) + np.arccos(rat)
        return float(np.clip(np.degrees(beta_body - alpha), 0.0, 90.0))

    # Auto-correct O5 side if geometry is flipped
    ang_top = _disk_angle(By_max, O5, L5)
    ang_bot = _disk_angle(By_min, O5, L5)
    if abs(ang_top) > 5 or abs(ang_bot - 90) > 5:
        O5  = mid - off * perp
        L5  = float(np.linalg.norm(O5 - P_top))

    def disk_angle(Cy):
        return _disk_angle(Cy, O5, L5)

    # L_lever: visual length of slotted lever from O4 (display only)
    L_lever_fixed = 95.0

    # ── quadratic drop coefficients ─────────────────────────────────────────
    # drop(theta) = a*theta + b*theta^2,  theta in degrees
    d45 = state['drop45']
    d90v= state['drop90']
    # Two equations: d45 = 45a + 2025b,  d90v = 90a + 8100b
    b_c = (d90v - 2.0*d45) / (8100.0 - 4050.0)
    a_c = (d45 - 2025.0*b_c) / 45.0

    return dict(
        mech_base     = mech_base,
        By_max        = By_max,
        By_min        = By_min,
        By_range      = By_range,
        phi_start     = phi_start,
        phi_bottom    = phi_bottom,
        fwd_arc       = fwd_arc,
        ret_arc       = ret_arc,
        qr_ratio      = qr_ratio,
        L_lever_fixed = L_lever_fixed,
        r_p           = r_p,
        beta_body     = beta_body,
        O5            = O5,
        L5            = L5,
        disk_angle    = disk_angle,
        a_c           = a_c,
        b_c           = b_c,
    )

mech = compute_mechanism()


def get_frame_data(phi):
    """Return all positions needed to draw one frame."""
    info    = mech['mech_base'](phi)
    Cx, Cy  = X_COLUMN, info['B'][1]
    theta   = mech['disk_angle'](Cy)
    drop    = mech['a_c'] * theta + mech['b_c'] * theta**2
    theta_r = np.radians(theta)
    Px = Cx + mech['r_p'] * np.cos(mech['beta_body'] - theta_r)
    Py = Cy + mech['r_p'] * np.sin(mech['beta_body'] - theta_r)
    return info, Cx, Cy, theta, drop, Px, Py


# ═══════════════════════════════════════════════════════════════════════════════
# SHAPE PATCH FACTORY
# ═══════════════════════════════════════════════════════════════════════════════
def make_shape_patch(cx, cy, size, theta_deg, shape, scale=1.0, alpha=0.85):
    theta_r = np.radians(theta_deg)
    kw = dict(fc='#ADD8E6', ec='#2a6496', lw=1.8, alpha=alpha, zorder=7)
    sz  = size * scale
    if shape == 'Disc':
        # Always 3/4 disc: local Q1 (0°–90°) is the CUT-OUT, rotating CW with theta_deg.
        # In matplotlib axes convention: angles are CCW from east (+x axis).
        # Local disc angle 0° = pointing right, 90° = pointing up.
        # After CW rotation by theta_deg:
        #   local  0° → axes angle = -theta_deg
        #   local 90° → axes angle = 90 - theta_deg
        # The gap spans from axes angle (-theta_deg) to (90 - theta_deg).
        # The FILLED portion is the remaining 270°: from (90 - theta_deg) to (-theta_deg + 360°).
        t1 = 90.0 - theta_deg          # gap upper edge  = filled arc start
        t2 = 360.0 - theta_deg         # gap lower edge  = filled arc end  (= t1 + 270)
        return mpatches.Wedge((cx, cy), sz, t1, t2, **kw)
    elif shape == 'Triangle':
        r = sz / np.sqrt(3)
        angs = [np.pi/2 - theta_r + i*2*np.pi/3 for i in range(3)]
        verts = [(cx + r*np.cos(a), cy + r*np.sin(a)) for a in angs]
        return Polygon(verts, closed=True, **kw)
    elif shape == 'Square':
        r = sz * np.sqrt(2) / 2
        angs = [np.pi/4 - theta_r + i*np.pi/2 for i in range(4)]
        verts = [(cx + r*np.cos(a), cy + r*np.sin(a)) for a in angs]
        return Polygon(verts, closed=True, **kw)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(19, 10), facecolor='#12121f')
fig.suptitle('Whitworth Quick-Return  ·  Interactive Shape Control',
             color='white', fontsize=13, fontweight='bold', y=0.98)

# Panel 1 – Mechanism view
ax_m = fig.add_axes([0.01, 0.10, 0.42, 0.84])
ax_m.set_facecolor('#090914')
ax_m.set_aspect('equal')
ax_m.set_xlim(-90, 125)
ax_m.set_ylim(-60, 60)
ax_m.set_title('Mechanism View', color='#7fdbff', fontsize=11, pad=5)
ax_m.tick_params(colors='#444', labelsize=7)
for s in ax_m.spines.values(): s.set_edgecolor('#1e1e3a')
ax_m.grid(True, color='#151530', lw=0.5, ls='--')

# Panel 2 – Shape display
ax_d = fig.add_axes([0.45, 0.10, 0.28, 0.84])
ax_d.set_facecolor('#090914')
ax_d.set_aspect('equal')
ax_d.set_xlim(-80, 80)
ax_d.set_ylim(-85, 70)
ax_d.set_title('Shape Motion  (centred at origin)', color='#7fdbff', fontsize=11, pad=5)
ax_d.tick_params(colors='#444', labelsize=7)
for s in ax_d.spines.values(): s.set_edgecolor('#1e1e3a')
ax_d.grid(True, color='#151530', lw=0.5, ls='--')

# Origin crosshair on panel 2
ax_d.axhline(0, color='#2a3a2a', lw=1.0, ls='--', zorder=1)
ax_d.axvline(0, color='#2a3a2a', lw=1.0, ls='--', zorder=1)
ax_d.text(2, 2, 'Origin', color='#3a6a3a', fontsize=7)

# ── RIGHT PANEL ──────────────────────────────────────────────────────────────
# Layout (top → bottom):
#   0.52–0.97  combined info+live panel  (link lengths LEFT | live readout RIGHT)
#   0.38–0.51  shape radio
#   0.26–0.38  text inputs (size / drop45 / drop90)
#   0.10–0.19  apply + pause buttons
#   0.02–0.09  speed button

# ── Combined top panel: link lengths (left) | live readout (right) ──────────
ax_info = fig.add_axes([0.755, 0.52, 0.235, 0.45], facecolor='#0a0a1a')
for s in ax_info.spines.values(): s.set_edgecolor('#2a2a50')
ax_info.axis('off')

# Left column header
ax_info.text(0.03, 0.98, 'Link Lengths',
             color='#7fdbff', fontsize=8.5, fontweight='bold',
             va='top', transform=ax_info.transAxes)
# Divider line between columns (using axes coordinates via plot)
ax_info.plot([0.52, 0.52], [0.0, 1.0], color='#2a2a50', lw=1.0,
             transform=ax_info.transAxes, clip_on=False)
# Right column header
ax_info.text(0.55, 0.98, 'Live Readout',
             color='#7fdbff', fontsize=8.5, fontweight='bold',
             va='top', transform=ax_info.transAxes)

info_txt = ax_info.text(0.03, 0.88, '', color='#c8e6ff', fontsize=7.8,
                        family='monospace', va='top',
                        transform=ax_info.transAxes, linespacing=1.6)

stat_txt = ax_info.text(0.55, 0.88, '', color='#99aacc', fontsize=7.8,
                        family='monospace', va='top',
                        transform=ax_info.transAxes, linespacing=1.6)

def refresh_info_panel():
    lines = [
        f"O2–O4  : {d_fix:.1f} mm",
        f"Crank  : {r_crank:.1f} mm",
        f"Arm    : {L_arm:.1f} mm",
        f"Lever  : {mech['L_lever_fixed']:.1f} mm",
        f"r_p    : {mech['r_p']:.2f} mm",
        f"Rod L5 : {mech['L5']:.2f} mm",
        f"Col x  : {X_COLUMN:.1f} mm",
        f"",
        f"Fwd    : {np.degrees(mech['fwd_arc']):.1f}°",
        f"Ret    : {np.degrees(mech['ret_arc']):.1f}°",
        f"QR = 2.000 (fixed)",
        f"(set by crank geometry)",
        f"",
        f"d@45°  : {state['drop45']:.2f} mm",
        f"d@90°  : {state['drop90']:.2f} mm",
    ]
    info_txt.set_text('\n'.join(lines))

refresh_info_panel()

# Shape radio buttons — below combined panel
ax_radio = fig.add_axes([0.758, 0.38, 0.235, 0.13], facecolor='#0a0a1a')
for s in ax_radio.spines.values(): s.set_edgecolor('#2a2a50')
ax_radio.set_title('Shape', color='#7fdbff', fontsize=9, pad=3)
radio = RadioButtons(ax_radio, ('Disc', 'Triangle', 'Square'), activecolor='#7fdbff')
for lbl in radio.labels:
    lbl.set_color('white'); lbl.set_fontsize(9)

# Text input boxes — below radio
def _tb(left, bottom, init, label):
    ax = fig.add_axes([left, bottom, 0.10, 0.042], facecolor='white')
    tb = TextBox(ax, label, initial=str(init), color='white')
    tb.label.set_color('#7fdbff'); tb.label.set_fontsize(8.5)
    return tb

tb_sz  = _tb(0.875, 0.315, state['size'],   'Size(mm):')
tb_d45 = _tb(0.875, 0.260, state['drop45'], 'Drop@45 :')
tb_d90 = _tb(0.875, 0.205, state['drop90'], 'Drop@90 :')

# APPLY button
ax_apply = fig.add_axes([0.840, 0.135, 0.145, 0.048])
btn_apply = Button(ax_apply, '✔  Apply Changes', color='#0a2a0a', hovercolor='#0d3d0d')
btn_apply.label.set_color('#4CAF50'); btn_apply.label.set_fontsize(9)

# Pending-change notification label
pending_lbl = fig.text(0.912, 0.188, '', color='#ffaa00', fontsize=8,
                       ha='center', va='top', style='italic')

# Pause / Speed buttons
ax_pause = fig.add_axes([0.758, 0.135, 0.075, 0.048])
btn_pause = Button(ax_pause, '⏸ Pause', color='#1a1a40', hovercolor='#252560')
btn_pause.label.set_color('#a0b0ff'); btn_pause.label.set_fontsize(8.5)

ax_speed = fig.add_axes([0.758, 0.075, 0.075, 0.048])
btn_speed = Button(ax_speed, '⏩ 1×', color='#1a1a40', hovercolor='#252560')
btn_speed.label.set_color('#ffd166'); btn_speed.label.set_fontsize(8.5)

# ── PHASE BARS on panel 1 ────────────────────────────────────────────────────
BAR_W = 105
ax_m.barh(-50, BAR_W, height=4, left=-80, color='#1a2a1a', zorder=2)
bar_f = ax_m.barh(-50, 0, height=4, left=-80, color='#4CAF50', zorder=3)[0]
ax_m.barh(-56, BAR_W, height=4, left=-80, color='#2a1a1a', zorder=2)
bar_r = ax_m.barh(-56, 0, height=4, left=-80, color='#f44336', zorder=3)[0]
ax_m.text(-80, -46.5, 'Forward',       color='#4CAF50', fontsize=6)
ax_m.text(-80, -52.5, 'Return (fast)', color='#f44336', fontsize=6)
txt_phase = ax_m.text(-80, 46, '', fontsize=9, fontweight='bold')

# Panel 2 display text
txt_disp = ax_d.text(-78, 58, '', color='#7fdbff', fontsize=8.5, family='monospace')

# ── REFERENCE GHOST SHAPES on panel 2 ───────────────────────────────────────
ref_artists = []

def update_panel2_refs():
    for a in ref_artists:
        try: a.remove()
        except: pass
    ref_artists.clear()
    d45 = state['drop45']; d90 = state['drop90']
    sh  = state['shape'];  sz  = state['size']
    for drop, ang, lab, col in [(0, 0, 'Start', '#4CAF50'),
                                 (-d45, 45, '45°',  '#FF9800'),
                                 (-d90, 90, '90°',  '#f44336')]:
        p = make_shape_patch(0, drop, sz, ang, sh, scale=0.009, alpha=0.08)
        if p: ax_d.add_patch(p); ref_artists.append(p)
        t = ax_d.text(34, drop + 2, lab, color=col, fontsize=9, fontweight='bold')
        ref_artists.append(t)
    for drop, col in [(0, '#334433'), (-d45, '#664400'), (-d90, '#442222')]:
        l = ax_d.axhline(drop, color=col, lw=0.8, ls=':', alpha=0.7)
        ref_artists.append(l)

update_panel2_refs()

# ── STATIC MECHANISM FURNITURE ───────────────────────────────────────────────
def draw_ground(ax, cx, cy, label, col='#ff6b6b'):
    ax.plot(cx, cy, 's', color=col, ms=9, zorder=8)
    ax.text(cx+3, cy-9, label, color=col, fontsize=8, fontweight='bold')
    for dy in [-3, -5, -7]:
        ax.plot([cx-5, cx+5], [cy+dy, cy+dy], '-', color='#555', lw=0.7)

draw_ground(ax_m, *O2, 'O₂')
draw_ground(ax_m, *O4, 'O₄')

o5_marker, = ax_m.plot([], [], 's', color='#c084fc', ms=9, zorder=8)
o5_label   = ax_m.text(0, 0, 'O₅', color='#c084fc', fontsize=8, fontweight='bold')

def refresh_o5_marker():
    o5_marker.set_data([mech['O5'][0]], [mech['O5'][1]])
    o5_label.set_position((mech['O5'][0]+3, mech['O5'][1]-9))

refresh_o5_marker()

# Sliding column
col_fill = ax_m.fill_betweenx([-60, 60], X_COLUMN-5, X_COLUMN+5,
                               color='#0d1f33', alpha=0.6, zorder=1)
col_line, = ax_m.plot([X_COLUMN, X_COLUMN], [-60, 60],
                       '-', color='#334455', lw=2.5, zorder=2)

# Origin dot on column (where shape starts in panel 1)
ax_m.plot(X_COLUMN, 0, '+', color='#3a6a3a', ms=14, mew=1.5, zorder=3)
ax_m.text(X_COLUMN+6, 1, 'col origin', color='#3a6a3a', fontsize=6)

# Mutable link artists
ln_crank,  = ax_m.plot([], [], '-', color='#ff6b6b', lw=4.0, zorder=5,  solid_capstyle='round')
ln_lever,  = ax_m.plot([], [], '-', color='#ffd166', lw=8.0, zorder=3,  alpha=0.40, solid_capstyle='round')
ln_lever2, = ax_m.plot([], [], '-', color='#ffd166', lw=1.2, zorder=4)
ln_yoke,   = ax_m.plot([], [], '-', color='#a8dadc', lw=3.0, zorder=5,  solid_capstyle='round')
ln_conrod, = ax_m.plot([], [], '-', color='#ff9f43', lw=3.5, zorder=8,  solid_capstyle='round')
ln_guide,  = ax_m.plot([], [], '-', color='#c084fc', lw=3.0, zorder=8,  solid_capstyle='round')
ln_arm,    = ax_m.plot([], [], '-', color='#ddeeff', lw=2.0, zorder=7,  solid_capstyle='round')

pt_A,  = ax_m.plot([], [], 'D', color='#06d6a0', ms=9,  zorder=9,  mec='white', mew=1.2)
pt_B,  = ax_m.plot([], [], 'o', color='#ffd166', ms=8,  zorder=9,  mec='white', mew=1.2)
pt_C,  = ax_m.plot([], [], 's', color='#a8dadc', ms=9,  zorder=10, mec='white', mew=1.2)
pt_P,  = ax_m.plot([], [], 'o', color='#ff9f43', ms=8,  zorder=11, mec='white', mew=1.5)

lA = ax_m.text(0, 0, 'A', color='#06d6a0', fontsize=8, fontweight='bold', zorder=12)
lB = ax_m.text(0, 0, 'B', color='#ffd166', fontsize=8, fontweight='bold', zorder=12)
lC = ax_m.text(0, 0, 'C', color='#a8dadc', fontsize=8, fontweight='bold', zorder=12)
lP = ax_m.text(0, 0, 'P', color='#ff9f43', fontsize=8, fontweight='bold', zorder=12)

for col_c, lbl in [('#ff6b6b','Crank O₂-A'), ('#ffd166','Slotted Lever'),
                    ('#a8dadc','Yoke B→C'), ('#ff9f43','Rod C→P'), ('#c084fc','Guide O₅→P')]:
    ax_m.plot([], [], '-', color=col_c, lw=3, label=lbl)
ax_m.legend(loc='upper right', fontsize=5.5, facecolor='#0a0a1a',
            edgecolor='#333', labelcolor='white')

# ═══════════════════════════════════════════════════════════════════════════════
# ANIMATION STATE
# ═══════════════════════════════════════════════════════════════════════════════
N_FR           = 360
_frame_counter = [0]
_slider_patch  = [None]
_shape_m       = [None]
_shape_d       = [None]


def build_phi_seq():
    omega = 2 * np.pi / N_FR
    return np.array([(mech['phi_start'] + i * omega) % (2*np.pi)
                     for i in range(N_FR)])

phi_seq = build_phi_seq()


def update(frame_ignored):
    if state['paused']:
        return []

    _frame_counter[0] = (_frame_counter[0] + state['speed']) % N_FR
    phi = phi_seq[_frame_counter[0]]

    info, Cx, Cy, theta_deg, drop, Px, Py = get_frame_data(phi)
    Ax, Ay = info['A']
    Bx, By = info['B']
    Lx = O4[0] + mech['L_lever_fixed'] * np.cos(info['psi'])
    Ly = O4[1] + mech['L_lever_fixed'] * np.sin(info['psi'])

    # ── links ────────────────────────────────────────────────────────────────
    ln_crank.set_data( [O2[0], Ax], [O2[1], Ay])
    ln_lever.set_data( [O4[0], Lx], [O4[1], Ly])
    ln_lever2.set_data([O4[0], Lx], [O4[1], Ly])
    ln_yoke.set_data(  [Bx,    Cx], [By,    Cy])
    ln_conrod.set_data([Cx,    Px], [Cy,    Py])
    ln_guide.set_data( [mech['O5'][0], Px], [mech['O5'][1], Py])
    ln_arm.set_data(   [Cx,    Px], [Cy,    Py])

    pt_A.set_data([Ax], [Ay]); pt_B.set_data([Bx], [By])
    pt_C.set_data([Cx], [Cy]); pt_P.set_data([Px], [Py])
    lA.set_position((Ax+4, Ay+4)); lB.set_position((Bx+4, By-9))
    lC.set_position((Cx+10, Cy)); lP.set_position((Px+4, Py+4))

    # ── slider box on panel 1 ────────────────────────────────────────────────
    if _slider_patch[0]:
        _slider_patch[0].remove()
    _slider_patch[0] = FancyBboxPatch(
        (Cx-7, Cy-9), 14, 18,
        boxstyle="round,pad=1.5",
        lw=1.5, ec='#a8dadc', fc='#0f2030', alpha=0.9, zorder=6)
    ax_m.add_patch(_slider_patch[0])

    # ── shape on mechanism panel – positioned at slider (Cx, Cy) ─────────────
    if _shape_m[0]: _shape_m[0].remove()
    _shape_m[0] = make_shape_patch(Cx, Cy, state['size'], theta_deg,
                                    state['shape'], scale=0.35)
    if _shape_m[0]: ax_m.add_patch(_shape_m[0])

    # ── shape on display panel – starts at (0,0), drops down ─────────────────
    # drop is always >= 0; we move shape down by drop amount
    if _shape_d[0]: _shape_d[0].remove()
    _shape_d[0] = make_shape_patch(0.0, -drop, state['size'], theta_deg,
                                    state['shape'], scale=0.55)
    if _shape_d[0]: ax_d.add_patch(_shape_d[0])

    # ── phase bars ───────────────────────────────────────────────────────────
    phi_rel = (phi - mech['phi_start']) % (2*np.pi)
    if phi_rel <= mech['fwd_arc']:
        ph, pc = 'FORWARD  (slow)', '#4CAF50'
        fp, rp = phi_rel / mech['fwd_arc'], 0.0
    else:
        ph, pc = 'RETURN  (fast)', '#f44336'
        fp, rp = 1.0, (phi_rel - mech['fwd_arc']) / mech['ret_arc']

    txt_phase.set_text(ph); txt_phase.set_color(pc)
    bar_f.set_width(fp * BAR_W)
    bar_r.set_width(float(np.clip(rp, 0, 1)) * BAR_W)

    # ── display text (panel 2 small label) ───────────────────────────────────
    txt_disp.set_text(
        f'Shape : {state["shape"]}\n'
        f'Rot   : {theta_deg:.1f}°\n'
        f'Drop  : {drop:.2f} mm')

    # ── live readout (right column of merged info panel) ──────────────────────
    stat_txt.set_text(
        f'Crank : {np.degrees(phi):6.1f}°\n'
        f'Theta : {theta_deg:5.1f}°\n'
        f'Drop  : {drop:5.2f} mm\n'
        f'Shape : {state["shape"]}\n'
        f'Speed : {state["speed"]}×\n'
        f'QR    : 2.000 (fixed)\n'
        f'Phase : {"FWD" if ph.startswith("F") else "RET"}')

    return []


# ═══════════════════════════════════════════════════════════════════════════════
# WIDGET CALLBACKS
# ═══════════════════════════════════════════════════════════════════════════════

def _full_recompute():
    """Recompute mechanism from current state, rebuild phi_seq, refresh panels."""
    global mech, phi_seq
    mech     = compute_mechanism()
    phi_seq  = build_phi_seq()
    _frame_counter[0] = 0           # reset to start
    refresh_info_panel()
    refresh_o5_marker()
    update_panel2_refs()
    pending_lbl.set_text('')
    fig.canvas.draw_idle()

def _mark_pending():
    pending_lbl.set_text('⚠ Pending — click Apply')
    fig.canvas.draw_idle()

def on_shape(label):
    pending['shape'] = label
    _mark_pending()

def on_size(text):
    try:
        pending['size'] = float(text)
        _mark_pending()
    except: pass

def on_d45(text):
    try:
        pending['drop45'] = float(text)
        _mark_pending()
    except: pass

def on_d90(text):
    try:
        pending['drop90'] = float(text)
        _mark_pending()
    except: pass

def on_apply(event):
    # Validate drop ordering
    d45 = pending.get('drop45', state['drop45'])
    d90 = pending.get('drop90', state['drop90'])
    if d45 >= d90:
        pending_lbl.set_text('✖ Need drop90 > drop45')
        fig.canvas.draw_idle()
        return
    # Commit pending → state
    state['shape']  = pending.get('shape',  state['shape'])
    state['size']   = pending.get('size',   state['size'])
    state['drop45'] = d45
    state['drop90'] = d90
    _full_recompute()

def on_pause(event):
    state['paused'] = not state['paused']
    btn_pause.label.set_text('▶ Play' if state['paused'] else '⏸ Pause')
    fig.canvas.draw_idle()

def on_speed(event):
    state['speed'] = 2 if state['speed'] == 1 else 1
    btn_speed.label.set_text(f'⏩ {state["speed"]}×')
    fig.canvas.draw_idle()

radio.on_clicked(on_shape)
tb_sz.on_submit(on_size)
tb_d45.on_submit(on_d45)
tb_d90.on_submit(on_d90)
btn_apply.on_clicked(on_apply)
btn_pause.on_clicked(on_pause)
btn_speed.on_clicked(on_speed)

# ═══════════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════════
ani = FuncAnimation(fig, update, frames=N_FR, interval=28,
                    blit=False, repeat=True)

print(
    f"\nWhitworth QR ready.\n"
    f"  O2–O4       : {d_fix} mm (fixed)\n"
    f"  Crank O2–A  : {r_crank} mm\n"
    f"  Arm O4–B    : {L_arm} mm\n"
    f"  Disk r_p    : {mech['r_p']:.2f} mm\n"
    f"  Rod L5      : {mech['L5']:.2f} mm\n"
    f"  phi_start   : {np.degrees(mech['phi_start']):.1f}° (slider at top)\n"
    f"  QR ratio    : {mech['qr_ratio']:.3f} : 1\n"
    f"\n  Shape in Panel 1 starts at slider top (By_max = {mech['By_max']:.2f} mm)\n"
    f"  Shape in Panel 2 starts at y=0 (origin), drop = 0\n",
    flush=True
)

plt.show()