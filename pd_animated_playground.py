"""
=============================================================================
PD Controller Animated Playground
=============================================================================

This script extends the PD controller playground with a **real-time animation**
of the physical mass–spring–damper system.  You can see:

    ● The mass (blue block) sliding left/right as position x(t) changes
    ● A coiled spring connecting the wall to the mass — stretches & compresses
    ● A dashpot (damper) drawn below the spring — resists velocity
    ● A red force arrow on the mass showing the control effort u(t)
    ● A green dashed line marking the setpoint (target position)
    ● A vertical cursor on the time-domain plots showing the current time

When you change any slider (Kp, Kd, dt, noise, delay, saturation), the
simulation re-runs and the animation replays so you can **see** how each
parameter affects the physical motion of the system.

Controls:
    - Move any slider  → re-simulate + replay animation
    - [Play / Pause]   → toggle animation playback
    - [Reset All]      → restore default slider values

Usage:
    python pd_animated_playground.py

Requirements:
    numpy, matplotlib  (see requirements.txt)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.widgets import Slider, Button
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# Global simulation parameters
# ─────────────────────────────────────────────────────────────────────────────

MASS = 1.0          # [kg]   plant inertia
DAMPING = 0.5       # [N·s/m] viscous friction
SPRING = 1.0        # [N/m]  spring stiffness
SETPOINT = 1.0      # step reference — we want x(t) → 1.0
T_FINAL = 20.0      # [s] simulation horizon
ANIM_INTERVAL = 30  # [ms] delay between animation frames (~33 fps)


# ─────────────────────────────────────────────────────────────────────────────
# Simulation engine (same physics as the original playground)
# ─────────────────────────────────────────────────────────────────────────────

def simulate(kp, kd, dt, noise_amp, delay_steps, saturation):
    """
    Run a discrete-time PD control loop on a 2nd-order mass–spring–damper.

    Returns
    -------
    t_arr, x_arr, u_arr, e_arr, xm_arr : ndarrays
        Time, true position, applied control, tracking error, measured pos.
    """
    n_steps = int(T_FINAL / dt)
    x, x_dot, prev_error = 0.0, 0.0, 0.0
    delay_buffer = deque([0.0] * max(delay_steps, 1),
                         maxlen=max(delay_steps, 1))

    t_arr  = np.zeros(n_steps)
    x_arr  = np.zeros(n_steps)
    u_arr  = np.zeros(n_steps)
    e_arr  = np.zeros(n_steps)
    xm_arr = np.zeros(n_steps)

    for i in range(n_steps):
        t = i * dt

        # ── 1. SENSOR: add Gaussian noise to position measurement ────────
        noise = np.random.normal(0, noise_amp) if noise_amp > 0 else 0.0
        x_measured = x + noise

        # ── 2. PD CONTROLLER ─────────────────────────────────────────────
        error = SETPOINT - x_measured
        d_error = (error - prev_error) / dt
        prev_error = error
        u_raw = kp * error + kd * d_error

        # ── 3. SATURATION (actuator limit) ───────────────────────────────
        u_clamped = np.clip(u_raw, -saturation, saturation)

        # ── 4. TRANSPORT DELAY ───────────────────────────────────────────
        delay_buffer.append(u_clamped)
        u_applied = delay_buffer[0] if delay_steps > 0 else u_clamped

        # ── 5. PLANT DYNAMICS (forward Euler) ────────────────────────────
        #    m·x'' = u - b·x' - k·x
        x_ddot = (u_applied - DAMPING * x_dot - SPRING * x) / MASS
        x_dot += x_ddot * dt
        x     += x_dot * dt

        # ── 6. RECORD ───────────────────────────────────────────────────
        t_arr[i]  = t
        x_arr[i]  = x
        u_arr[i]  = u_applied
        e_arr[i]  = error
        xm_arr[i] = x_measured

    return t_arr, x_arr, u_arr, e_arr, xm_arr


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers for the mechanical schematic
# ─────────────────────────────────────────────────────────────────────────────

def make_spring_path(x_start, x_end, y_center, n_coils=8, amplitude=0.12):
    """
    Generate x, y arrays for a zig-zag spring between two x-positions.

    The spring has `n_coils` full zig-zag cycles.  As the mass moves,
    x_end changes, so the coils stretch or compress — exactly like a
    real spring.

    Parameters
    ----------
    x_start, x_end : float
        Horizontal positions of the two attachment points.
    y_center : float
        Vertical center of the spring.
    n_coils : int
        Number of full zig-zag periods.
    amplitude : float
        Vertical half-height of the zig-zag.
    """
    # Short straight leads at each end (10 % of total length each)
    length = x_end - x_start
    lead = length * 0.10
    coil_start = x_start + lead
    coil_end   = x_end   - lead

    # Lead-in
    xs = [x_start, coil_start]
    ys = [y_center, y_center]

    # Zig-zag coils: each coil is two half-segments (up then down)
    n_points = n_coils * 2
    coil_xs = np.linspace(coil_start, coil_end, n_points + 1)
    for j in range(n_points + 1):
        xs.append(coil_xs[j])
        # Alternate between +amplitude and -amplitude
        if j == 0 or j == n_points:
            ys.append(y_center)          # start/end at center
        elif j % 2 == 1:
            ys.append(y_center + amplitude)
        else:
            ys.append(y_center - amplitude)

    # Lead-out
    xs.append(x_end)
    ys.append(y_center)

    return xs, ys


def make_damper_path(x_start, x_end, y_center, width=0.08, piston_frac=0.5):
    """
    Generate line segments for a simple dashpot (damper) symbol.

    The damper is drawn as:
        ─────[  ├──|──┤  ]─────
    i.e. a cylinder with a piston rod inside.  As the mass moves, the
    piston slides inside the cylinder — visually showing velocity-dependent
    resistance.

    Parameters
    ----------
    x_start, x_end : float
        Horizontal attachment points.
    y_center : float
        Vertical center.
    width : float
        Half-height of the cylinder.
    piston_frac : float
        How far along the cylinder the piston head sits (0–1).
    """
    length = x_end - x_start
    lead = length * 0.15
    cyl_start = x_start + lead
    cyl_end   = x_start + lead + length * 0.55
    piston_x  = cyl_start + (cyl_end - cyl_start) * piston_frac

    segments = []

    # Left rod: from x_start to cylinder start
    segments.append(([x_start, cyl_start], [y_center, y_center]))

    # Cylinder body (open rectangle, open on the right side)
    segments.append(([cyl_start, cyl_start], [y_center - width, y_center + width]))
    segments.append(([cyl_start, cyl_end],   [y_center + width, y_center + width]))
    segments.append(([cyl_start, cyl_end],   [y_center - width, y_center - width]))

    # Piston head (vertical bar inside cylinder)
    segments.append(([piston_x, piston_x],
                     [y_center - width * 0.85, y_center + width * 0.85]))

    # Piston rod: from piston head to x_end
    segments.append(([piston_x, x_end], [y_center, y_center]))

    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Build the animated playground
# ─────────────────────────────────────────────────────────────────────────────

def build_animated_playground():
    """
    Create a two-panel figure:
        LEFT  — animated mechanical schematic (wall + spring + damper + mass)
        RIGHT — three stacked time-domain plots with a moving cursor

    Plus sliders, metrics bar, play/pause, and reset at the bottom.
    """

    # =====================================================================
    # FIGURE LAYOUT
    # =====================================================================
    #
    #  y 0.97 ┌──────────────────────────────────────────────────────────┐
    #         │  LEFT: mechanical animation  │  RIGHT: 3 stacked plots   │
    #  y 0.40 └──────────────────────────────────────────────────────────┘
    #  y 0.34 ┌──── metrics bar ─────────────────────────────────────────┐
    #  y 0.28 └──────────────────────────────────────────────────────────┘
    #  y 0.24 ┌──── sliders (2 cols × 3 rows) ──────────────────────────┐
    #  y 0.04 └──────────────────────────────────────────────────────────┘
    #  y 0.01 ┌── [Play/Pause]  [Reset All] ────────────────────────────┐

    fig = plt.figure(figsize=(16, 10))
    fig.canvas.manager.set_window_title(
        "PD Controller — Animated Mass-Spring-Damper Playground")
    fig.patch.set_facecolor("#fafafa")

    # ── Left panel: mechanical animation ──────────────────────────────────
    # This axes shows the physical system: a wall on the left, a spring and
    # damper connecting the wall to a sliding mass block, a setpoint marker,
    # and a force arrow representing the control signal u(t).
    ax_mech = fig.add_axes([0.02, 0.40, 0.38, 0.57])
    ax_mech.set_xlim(-0.5, 3.5)
    ax_mech.set_ylim(-0.8, 0.8)
    ax_mech.set_aspect("equal")
    ax_mech.set_title("Mass–Spring–Damper System", fontweight="bold",
                      fontsize=11)
    ax_mech.axis("off")

    # ── Right panel: three stacked time-domain plots ─────────────────────
    plot_l = 0.46
    plot_w = 0.52
    ax_pos  = fig.add_axes([plot_l, 0.72, plot_w, 0.24])
    ax_ctrl = fig.add_axes([plot_l, 0.55, plot_w, 0.14])
    ax_err  = fig.add_axes([plot_l, 0.40, plot_w, 0.12])

    # ── Metrics bar ──────────────────────────────────────────────────────
    ax_info = fig.add_axes([0.02, 0.32, 0.96, 0.06])
    ax_info.axis("off")

    # ── Slider axes (2 columns × 3 rows) ────────────────────────────────
    sl_w = 0.35;  sl_h = 0.018
    c1 = 0.10;    c2 = 0.56
    ry = [0.23, 0.18, 0.13]

    ax_kp    = fig.add_axes([c1, ry[0], sl_w, sl_h])
    ax_kd    = fig.add_axes([c2, ry[0], sl_w, sl_h])
    ax_dt    = fig.add_axes([c1, ry[1], sl_w, sl_h])
    ax_noise = fig.add_axes([c2, ry[1], sl_w, sl_h])
    ax_delay = fig.add_axes([c1, ry[2], sl_w, sl_h])
    ax_sat   = fig.add_axes([c2, ry[2], sl_w, sl_h])

    # ── Sliders ──────────────────────────────────────────────────────────
    s_kp    = Slider(ax_kp,    "Kp",          0, 50,  valinit=10,  valstep=0.5,  color="#2196F3")
    s_kd    = Slider(ax_kd,    "Kd",          0, 20,  valinit=5,   valstep=0.25, color="#4CAF50")
    s_dt    = Slider(ax_dt,    "dt",      0.005, 0.5, valinit=0.02,valstep=0.005,color="#FF9800")
    s_noise = Slider(ax_noise, "Noise σ",     0, 0.5, valinit=0,   valstep=0.01, color="#E91E63")
    s_delay = Slider(ax_delay, "Delay steps", 0, 50,  valinit=0,   valstep=1,    color="#9C27B0")
    s_sat   = Slider(ax_sat,   "Saturation",  1, 200, valinit=100, valstep=1,    color="#795548")

    # =====================================================================
    # INITIAL SIMULATION
    # =====================================================================

    sim = {}  # mutable container so nested functions can update it

    def run_sim():
        """Run simulation with current slider values and store results."""
        np.random.seed(42)  # reproducible noise for fair comparison
        t, x, u, e, xm = simulate(
            kp=s_kp.val, kd=s_kd.val, dt=s_dt.val,
            noise_amp=s_noise.val, delay_steps=int(s_delay.val),
            saturation=s_sat.val,
        )
        sim["t"] = t;  sim["x"] = x;  sim["u"] = u
        sim["e"] = e;  sim["xm"] = xm
        # Decide how many simulation steps to skip per animation frame
        # so the animation always takes roughly the same wall-clock time
        # regardless of dt (more steps when dt is small).
        target_frames = 400  # aim for ~400 frames total
        sim["skip"] = max(1, len(t) // target_frames)

    run_sim()

    # =====================================================================
    # TIME-DOMAIN PLOTS (right side)
    # =====================================================================

    # Position plot
    (line_x,)  = ax_pos.plot(sim["t"], sim["x"],  "b-", lw=1.5,
                             label="True position")
    (line_xm,) = ax_pos.plot(sim["t"], sim["xm"], "c.", ms=1, alpha=0.3,
                             label="Measured (noisy)")
    ax_pos.axhline(SETPOINT, color="r", ls="--", lw=1, label="Setpoint")
    ax_pos.set_ylabel("x(t)")
    ax_pos.set_title("Position", fontweight="bold", fontsize=10)
    ax_pos.legend(loc="upper right", fontsize=7)
    ax_pos.grid(True, alpha=0.3)

    # Control signal plot
    (line_u,) = ax_ctrl.plot(sim["t"], sim["u"], "g-", lw=1, label="u(t)")
    ax_ctrl.set_ylabel("u(t)")
    ax_ctrl.set_title("Control Signal", fontweight="bold", fontsize=10)
    ax_ctrl.legend(loc="upper right", fontsize=7)
    ax_ctrl.grid(True, alpha=0.3)

    # Error plot
    (line_e,) = ax_err.plot(sim["t"], sim["e"], "m-", lw=1, label="e(t)")
    ax_err.axhline(0, color="gray", ls="--", lw=0.6)
    ax_err.set_xlabel("Time [s]")
    ax_err.set_ylabel("e(t)")
    ax_err.set_title("Tracking Error", fontweight="bold", fontsize=10)
    ax_err.legend(loc="upper right", fontsize=7)
    ax_err.grid(True, alpha=0.3)

    # Vertical cursor lines — these sweep across the plots in sync with
    # the animation so you can see exactly which point in time corresponds
    # to the current physical configuration.
    cursor_pos  = ax_pos.axvline(0,  color="k", lw=0.8, alpha=0.5)
    cursor_ctrl = ax_ctrl.axvline(0, color="k", lw=0.8, alpha=0.5)
    cursor_err  = ax_err.axvline(0,  color="k", lw=0.8, alpha=0.5)

    # =====================================================================
    # MECHANICAL SCHEMATIC (left side) — initial drawing
    # =====================================================================

    # --- Wall (hatched rectangle on the far left) ---
    wall = patches.FancyBboxPatch((-0.45, -0.55), 0.15, 1.1,
                                   boxstyle="square,pad=0",
                                   facecolor="#888888", edgecolor="black",
                                   linewidth=1.5)
    ax_mech.add_patch(wall)
    # Hatch lines on the wall to indicate it's fixed/grounded
    for yh in np.linspace(-0.50, 0.50, 8):
        ax_mech.plot([-0.45, -0.30], [yh, yh + 0.06], "k-", lw=0.6)

    # --- Ground line (floor under the mass) ---
    ax_mech.plot([-0.5, 3.5], [-0.55, -0.55], "k-", lw=2)

    # --- Setpoint marker (green dashed vertical line) ---
    # The setpoint is at x = SETPOINT.  We scale it for the drawing:
    #   drawing_x = wall_right + rest_gap + position * scale
    WALL_RIGHT = -0.30   # right edge of the wall
    REST_GAP   = 0.6     # natural length of spring+damper at x=0
    SCALE      = 1.2     # pixels per unit of x(t)
    sp_draw_x = WALL_RIGHT + REST_GAP + SETPOINT * SCALE
    ax_mech.axvline(sp_draw_x, color="green", ls="--", lw=1.5, alpha=0.7)
    ax_mech.text(sp_draw_x, 0.70, "setpoint", ha="center", fontsize=8,
                 color="green", fontweight="bold")

    # --- Mass block (will be repositioned each frame) ---
    MASS_W = 0.40  # width of the mass block
    MASS_H = 0.50  # height
    mass_x0 = WALL_RIGHT + REST_GAP  # initial position (x=0)
    mass_rect = patches.FancyBboxPatch(
        (mass_x0, -MASS_H / 2), MASS_W, MASS_H,
        boxstyle="round,pad=0.03",
        facecolor="#42A5F5", edgecolor="#1565C0", linewidth=2)
    ax_mech.add_patch(mass_rect)

    # Label on the mass
    mass_label = ax_mech.text(mass_x0 + MASS_W / 2, 0, "m",
                              ha="center", va="center",
                              fontsize=14, fontweight="bold", color="white")

    # --- Spring (zig-zag line from wall to mass, upper path) ---
    spring_y = 0.15  # vertical center of the spring
    sx, sy = make_spring_path(WALL_RIGHT, mass_x0, spring_y)
    (spring_line,) = ax_mech.plot(sx, sy, "k-", lw=1.5)

    # Spring label
    spring_label = ax_mech.text((WALL_RIGHT + mass_x0) / 2, spring_y + 0.22,
                                "k (spring)", ha="center", fontsize=7,
                                color="#555")

    # --- Damper (lower path) ---
    damper_y = -0.15
    damper_segs_data = make_damper_path(WALL_RIGHT, mass_x0, damper_y)
    damper_lines = []
    for seg_x, seg_y in damper_segs_data:
        (dl,) = ax_mech.plot(seg_x, seg_y, "k-", lw=1.5)
        damper_lines.append(dl)

    # Damper label
    damper_label = ax_mech.text((WALL_RIGHT + mass_x0) / 2, damper_y - 0.22,
                                "b (damper)", ha="center", fontsize=7,
                                color="#555")

    # --- Force arrow (red arrow on the mass showing u(t)) ---
    # We use annotate with an arrow; the arrow length is proportional to u.
    force_arrow = ax_mech.annotate(
        "", xy=(mass_x0 + MASS_W + 0.5, 0),
        xytext=(mass_x0 + MASS_W, 0),
        arrowprops=dict(arrowstyle="->,head_width=0.12,head_length=0.08",
                        color="red", lw=2.5),
    )
    force_text = ax_mech.text(mass_x0 + MASS_W + 0.55, 0.12, "u=0.00",
                              fontsize=8, color="red", fontweight="bold")

    # --- Time display ---
    time_text = ax_mech.text(3.4, 0.70, "t = 0.000 s", ha="right",
                             fontsize=9, fontfamily="monospace",
                             bbox=dict(boxstyle="round,pad=0.3",
                                       facecolor="white", alpha=0.8))

    # =====================================================================
    # METRICS BAR
    # =====================================================================

    def compute_metrics(t, x, u, e):
        peak = np.max(x)
        overshoot = max(0.0, (peak - SETPOINT) / SETPOINT * 100)
        tail = max(1, len(e) // 10)
        ss_err = np.mean(np.abs(e[-tail:]))
        idx90 = np.where(x >= 0.9 * SETPOINT)[0]
        rise = t[idx90[0]] if len(idx90) > 0 else float("inf")
        band = np.where(np.abs(x - SETPOINT) > 0.05 * SETPOINT)[0]
        settle = t[band[-1]] if len(band) > 0 else 0.0
        u_rms = np.sqrt(np.mean(u ** 2))
        unstable = np.any(np.abs(x) > 10 * abs(SETPOINT))
        tag = "UNSTABLE" if unstable else "Stable"
        return (f"{tag}  |  Overshoot: {overshoot:.1f}%  |  "
                f"Rise(90%): {rise:.3f}s  |  Settle(5%): {settle:.3f}s  |  "
                f"SS err: {ss_err:.4f}  |  Ctrl RMS: {u_rms:.2f}")

    info_text = ax_info.text(
        0.5, 0.5, compute_metrics(sim["t"], sim["x"], sim["u"], sim["e"]),
        transform=ax_info.transAxes, fontsize=10,
        va="center", ha="center", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e3f2fd",
                  edgecolor="#90caf9", alpha=0.95))

    # =====================================================================
    # ANIMATION
    # =====================================================================

    state = {"frame": 0, "playing": True}

    def update_plots():
        """Refresh the static time-domain plot lines and axis limits."""
        t = sim["t"]; x = sim["x"]; u = sim["u"]
        e = sim["e"]; xm = sim["xm"]

        line_x.set_data(t, x)
        line_xm.set_data(t, xm)
        line_u.set_data(t, u)
        line_e.set_data(t, e)

        for ax, arrs in [(ax_pos, [x, xm]), (ax_ctrl, [u]), (ax_err, [e])]:
            ax.set_xlim(t[0], t[-1])
            d = np.concatenate(arrs)
            lo, hi = np.nanmin(d), np.nanmax(d)
            m = max(0.1, (hi - lo) * 0.1)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.set_ylim(lo - m, hi + m)
            else:
                ax.set_ylim(-10, 10)

        info_text.set_text(compute_metrics(t, x, u, e))

    def animate(frame_num):
        """
        Called every ANIM_INTERVAL ms by FuncAnimation.

        Each call advances the simulation index by `skip` steps and redraws:
          1. The mass block at the new position
          2. The spring (recomputed zig-zag)
          3. The damper (recomputed piston position)
          4. The force arrow (length ∝ u(t))
          5. The time cursor on the plots
        """
        if not state["playing"]:
            return []

        idx = state["frame"]
        skip = sim["skip"]
        t_arr = sim["t"]; x_arr = sim["x"]; u_arr = sim["u"]
        n = len(t_arr)

        if idx >= n:
            # Loop back to start when animation finishes
            state["frame"] = 0
            idx = 0

        # Current values
        t_now = t_arr[idx]
        x_now = x_arr[idx]
        u_now = u_arr[idx]

        # Clamp drawing position so the mass doesn't fly off-screen
        x_draw = np.clip(x_now, -0.8, 2.5)
        mass_left = WALL_RIGHT + REST_GAP + x_draw * SCALE

        # ── 1. Move the mass block ───────────────────────────────────────
        mass_rect.set_x(mass_left)
        mass_label.set_x(mass_left + MASS_W / 2)

        # ── 2. Redraw the spring ─────────────────────────────────────────
        # The spring stretches/compresses as the mass moves — you can see
        # the coils getting tighter (compressed) or wider (stretched).
        sx, sy = make_spring_path(WALL_RIGHT, mass_left, spring_y)
        spring_line.set_data(sx, sy)
        spring_label.set_x((WALL_RIGHT + mass_left) / 2)

        # ── 3. Redraw the damper ─────────────────────────────────────────
        # The piston slides inside the cylinder proportionally to position.
        # This visually represents the velocity-dependent resistance force.
        piston_frac = np.clip(0.3 + x_draw * 0.25, 0.1, 0.9)
        new_segs = make_damper_path(WALL_RIGHT, mass_left, damper_y,
                                    piston_frac=piston_frac)
        for dl, (seg_x, seg_y) in zip(damper_lines, new_segs):
            dl.set_data(seg_x, seg_y)
        damper_label.set_x((WALL_RIGHT + mass_left) / 2)

        # ── 4. Update force arrow ────────────────────────────────────────
        # Arrow length is proportional to u(t), capped for readability.
        # Positive u → arrow points right (pushing mass toward setpoint).
        # Negative u → arrow points left (pulling mass back).
        u_draw = np.clip(u_now * 0.02, -0.8, 0.8)  # scale for visibility
        arrow_start_x = mass_left + MASS_W
        arrow_end_x   = arrow_start_x + u_draw

        force_arrow.xy = (arrow_end_x, 0)
        force_arrow.set_position((arrow_start_x, 0))
        # Color: red for positive (push right), blue for negative (pull left)
        arrow_color = "#D32F2F" if u_now >= 0 else "#1565C0"
        force_arrow.arrowprops["color"] = arrow_color
        force_text.set_x(max(arrow_start_x, arrow_end_x) + 0.08)
        force_text.set_text(f"u={u_now:.1f}")
        force_text.set_color(arrow_color)

        # ── 5. Update time display ───────────────────────────────────────
        time_text.set_text(f"t = {t_now:.2f} s")

        # ── 6. Move cursors on the time-domain plots ─────────────────────
        cursor_pos.set_xdata([t_now, t_now])
        cursor_ctrl.set_xdata([t_now, t_now])
        cursor_err.set_xdata([t_now, t_now])

        # Advance frame index
        state["frame"] = idx + skip

        return [mass_rect, mass_label, spring_line, force_arrow, force_text,
                time_text, cursor_pos, cursor_ctrl, cursor_err,
                spring_label, damper_label] + damper_lines

    # Create the animation object
    anim = animation.FuncAnimation(
        fig, animate,
        interval=ANIM_INTERVAL,
        blit=False,       # blit=False for compatibility with widgets
        cache_frame_data=False,
    )

    # =====================================================================
    # SLIDER CALLBACKS
    # =====================================================================

    def on_slider_change(val):
        """Re-simulate and restart animation when any slider moves."""
        run_sim()
        update_plots()
        state["frame"] = 0  # restart animation from t=0
        fig.canvas.draw_idle()

    for s in [s_kp, s_kd, s_dt, s_noise, s_delay, s_sat]:
        s.on_changed(on_slider_change)

    # =====================================================================
    # BUTTONS
    # =====================================================================

    # Play / Pause button
    ax_play = fig.add_axes([0.35, 0.06, 0.12, 0.04])
    btn_play = Button(ax_play, "Pause", color="#E8F5E9", hovercolor="#C8E6C9")

    def toggle_play(event):
        state["playing"] = not state["playing"]
        btn_play.label.set_text("Play" if not state["playing"] else "Pause")
        fig.canvas.draw_idle()

    btn_play.on_clicked(toggle_play)

    # Reset button
    ax_reset = fig.add_axes([0.52, 0.06, 0.12, 0.04])
    btn_reset = Button(ax_reset, "Reset All", color="#EEEEEE",
                       hovercolor="#BDBDBD")

    def reset(event):
        for s in [s_kp, s_kd, s_dt, s_noise, s_delay, s_sat]:
            s.reset()

    btn_reset.on_clicked(reset)

    # =====================================================================
    # SHOW
    # =====================================================================
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 65)
    print("  PD Controller — Animated Mass-Spring-Damper Playground")
    print("  Move sliders to re-simulate. Watch the mass respond!")
    print("=" * 65)

    build_animated_playground()
