"""
=============================================================================
PD Controller Playground — Interactive Exploration of Control Theory Concepts
=============================================================================

This script simulates a Proportional-Derivative (PD) controller driving a
simple second-order plant (mass–spring–damper style) and lets you tweak
every knob that matters in practice:

    Kp  — Proportional gain    (how hard we push toward the setpoint)
    Kd  — Derivative gain      (how hard we resist fast changes / damping)
    dt  — Sampling period       (discrete time-step of the controller)
    Noise amplitude             (sensor noise injected into the measurement)
    Transport delay             (pure time-delay before the control signal
                                 reaches the plant — models actuator / network lag)
    Actuator saturation         (hard limit on the maximum control effort)

By moving the sliders you can directly observe the classical phenomena:

    ● Instability          — system diverges when gains or delay are too large
    ● Oscillation          — underdamped response with overshoot & ringing
    ● Steady-state error   — PD has no integrator, so a constant disturbance
                             or certain plant types leave a residual offset
    ● Noise amplification  — the derivative term amplifies high-frequency
                             sensor noise, producing a jittery control signal

Plant model (continuous):
    m * x''(t) = u(t) - b * x'(t) - k * x(t)

where
    m = 1.0   mass
    b = 0.5   viscous damping
    k = 1.0   spring stiffness
    u(t)      control force (output of the PD controller, possibly delayed
              and saturated)

The controller computes:
    e(t)  = setpoint - x_measured(t)          # tracking error
    u(t)  = clamp( Kp * e(t) + Kd * de/dt , -sat, +sat )

where x_measured = x_true + noise, and the clamp enforces actuator saturation.

Usage:
    python pd_controller_playground.py

Requirements:
    numpy, matplotlib  (see requirements.txt)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# Global simulation parameters (defaults — overridden by sliders at runtime)
# ─────────────────────────────────────────────────────────────────────────────

# --- Plant physical constants ---
MASS = 1.0          # [kg]   inertia of the plant
DAMPING = 0.5       # [N·s/m] viscous friction coefficient
SPRING = 1.0        # [N/m]  restoring spring constant

# --- Setpoint (reference) signal ---
SETPOINT = 1.0      # step input: we want the plant output to reach this value

# --- Simulation horizon ---
T_FINAL = 20.0      # [s] total simulation time


# ─────────────────────────────────────────────────────────────────────────────
# Simulation engine
# ─────────────────────────────────────────────────────────────────────────────

def simulate(kp, kd, dt, noise_amp, delay_steps, saturation):
    """
    Run a discrete-time PD control loop on the continuous plant.

    Parameters
    ----------
    kp : float
        Proportional gain.  Larger Kp → faster response but more overshoot.
    kd : float
        Derivative gain.  Larger Kd → more damping, but amplifies noise.
    dt : float
        Controller sampling period [s].  Coarser dt degrades performance and
        can destabilise the loop (Nyquist / Shannon limit).
    noise_amp : float
        Standard deviation of additive Gaussian sensor noise on the position
        measurement.  Models real-world sensor imperfections.
    delay_steps : int
        Number of time-steps of pure transport delay applied to the control
        signal before it reaches the plant.  Models actuator lag, network
        latency, or computational pipeline delay.  Delay is a classic source
        of instability in feedback systems.
    saturation : float
        Symmetric hard limit on the control effort: |u| ≤ saturation.
        Models physical actuator limits (e.g. motor max torque, valve fully
        open).  Saturation causes "integrator windup" in PID (not present
        here since we have no I term) and limits how fast the system can
        respond.

    Returns
    -------
    t_arr : ndarray
        Time vector [s].
    x_arr : ndarray
        True plant position over time.
    u_arr : ndarray
        Control signal actually applied to the plant (after delay & clamp).
    e_arr : ndarray
        Tracking error (setpoint − measured position) over time.
    xm_arr : ndarray
        Measured (noisy) position over time.
    """

    # Number of simulation steps
    n_steps = int(T_FINAL / dt)

    # --- State variables for the plant (2nd-order → two states) ---
    x = 0.0       # position  [m]
    x_dot = 0.0   # velocity  [m/s]

    # --- Controller memory ---
    prev_error = 0.0   # previous error for finite-difference derivative

    # --- Delay buffer -----------------------------------------------------------
    # We model pure transport delay as a FIFO queue of length `delay_steps`.
    # Each time-step the controller pushes its computed u into the queue;
    # the plant receives the value that was pushed `delay_steps` ago.
    # When delay_steps == 0 the queue is bypassed (no delay).
    # ---------------------------------------------------------------------------
    delay_buffer = deque([0.0] * max(delay_steps, 1), maxlen=max(delay_steps, 1))

    # --- Storage arrays for plotting ---
    t_arr = np.zeros(n_steps)
    x_arr = np.zeros(n_steps)
    u_arr = np.zeros(n_steps)
    e_arr = np.zeros(n_steps)
    xm_arr = np.zeros(n_steps)

    for i in range(n_steps):
        t = i * dt

        # ── 1. SENSOR: measure position (with noise) ──────────────────────
        # In practice, sensors (encoders, accelerometers, GPS, …) always add
        # some amount of noise.  The derivative term Kd * de/dt will amplify
        # this noise because differentiation is a high-pass operation.
        noise = np.random.normal(0, noise_amp) if noise_amp > 0 else 0.0
        x_measured = x + noise

        # ── 2. CONTROLLER: compute PD control law ─────────────────────────
        error = SETPOINT - x_measured          # proportional error
        d_error = (error - prev_error) / dt    # numerical derivative (backward diff)
        prev_error = error

        # Raw (unsaturated, undelayed) control effort
        u_raw = kp * error + kd * d_error

        # ── 3. SATURATION: clamp control effort ──────────────────────────
        # Real actuators have finite authority.  If we ask for more force
        # than the actuator can deliver, the output is clipped.  This
        # nonlinearity can degrade performance and cause limit-cycle
        # oscillations.
        u_clamped = np.clip(u_raw, -saturation, saturation)

        # ── 4. DELAY: push into delay buffer, pop the oldest value ────────
        # Transport delay shifts the phase of the loop gain, reducing the
        # phase margin.  Enough delay will make a stable system unstable.
        delay_buffer.append(u_clamped)
        if delay_steps > 0:
            u_applied = delay_buffer[0]   # oldest entry = delayed signal
        else:
            u_applied = u_clamped         # no delay → immediate application

        # ── 5. PLANT DYNAMICS: Euler integration of  m·x'' = u - b·x' - k·x
        # This is a simple forward-Euler discretisation.  For very large dt
        # the integration itself becomes inaccurate / unstable, which is
        # *also* something you can observe in the playground.
        x_ddot = (u_applied - DAMPING * x_dot - SPRING * x) / MASS
        x_dot += x_ddot * dt
        x += x_dot * dt

        # ── 6. RECORD ─────────────────────────────────────────────────────
        t_arr[i] = t
        x_arr[i] = x
        u_arr[i] = u_applied
        e_arr[i] = error
        xm_arr[i] = x_measured

    return t_arr, x_arr, u_arr, e_arr, xm_arr


# ─────────────────────────────────────────────────────────────────────────────
# Interactive figure with sliders
# ─────────────────────────────────────────────────────────────────────────────

def build_playground():
    """
    Construct the matplotlib figure with three subplots and six sliders.

    Subplots
    --------
    1. **Position vs Time** — true position, noisy measurement, and setpoint.
       Look for overshoot, oscillation, steady-state error, and divergence.
    2. **Control Signal vs Time** — the force applied to the plant.
       Look for saturation clipping, noise-induced jitter, and large spikes.
    3. **Tracking Error vs Time** — (setpoint − measured).
       A non-zero final value indicates steady-state error.

    Sliders
    -------
    Kp, Kd, dt, Noise, Delay, Saturation — see `simulate()` docstring.
    """

    # ── Create figure and axes ────────────────────────────────────────────
    # Layout strategy:
    #   Top region    (y 0.42–0.97) : three stacked plots (full width)
    #   Middle region (y 0.34–0.40) : metrics text bar
    #   Bottom region (y 0.03–0.30) : 6 sliders in 2 columns + reset button
    fig = plt.figure(figsize=(13, 10))
    fig.canvas.manager.set_window_title("PD Controller Playground")
    fig.patch.set_facecolor("#f5f5f5")

    plot_left = 0.08
    plot_width = 0.88

    ax_pos  = fig.add_axes([plot_left, 0.72, plot_width, 0.24])  # position plot
    ax_ctrl = fig.add_axes([plot_left, 0.52, plot_width, 0.16])  # control signal
    ax_err  = fig.add_axes([plot_left, 0.36, plot_width, 0.13])  # error plot

    # ── Metrics text area (horizontal bar between plots and sliders) ──────
    ax_info = fig.add_axes([plot_left, 0.27, plot_width, 0.07])
    ax_info.axis("off")

    # ── Slider axes (2 columns × 3 rows at the bottom) ───────────────────
    # Left column: Kp, dt, Delay
    # Right column: Kd, Noise, Saturation
    sl_w = 0.35          # slider width
    sl_h = 0.020         # slider height
    col1_left = 0.12     # left column x
    col2_left = 0.58     # right column x
    row_ys = [0.19, 0.13, 0.07]  # y positions for 3 rows

    ax_kp    = fig.add_axes([col1_left, row_ys[0], sl_w, sl_h])
    ax_kd    = fig.add_axes([col2_left, row_ys[0], sl_w, sl_h])
    ax_dt    = fig.add_axes([col1_left, row_ys[1], sl_w, sl_h])
    ax_noise = fig.add_axes([col2_left, row_ys[1], sl_w, sl_h])
    ax_delay = fig.add_axes([col1_left, row_ys[2], sl_w, sl_h])
    ax_sat   = fig.add_axes([col2_left, row_ys[2], sl_w, sl_h])

    # ── Create sliders ────────────────────────────────────────────────────
    # Kp: Proportional gain
    #   Low  → sluggish response, large steady-state error (for type-0 plant)
    #   High → fast but oscillatory / unstable
    s_kp = Slider(ax_kp, "Kp", 0.0, 50.0, valinit=10.0, valstep=0.5,
                  color="#2196F3")

    # Kd: Derivative gain
    #   Low  → underdamped (ringing)
    #   High → overdamped (slow) and amplifies sensor noise
    s_kd = Slider(ax_kd, "Kd", 0.0, 20.0, valinit=5.0, valstep=0.25,
                  color="#4CAF50")

    # dt: Sampling period
    #   Small → accurate discretisation, smooth curves
    #   Large → aliasing, poor derivative estimate, potential instability
    #   (Shannon: must sample > 2× the highest frequency of interest)
    s_dt = Slider(ax_dt, "dt", 0.005, 0.5, valinit=0.02, valstep=0.005,
                  color="#FF9800")

    # Noise amplitude (std dev of Gaussian sensor noise)
    #   0   → ideal sensor
    #   >0  → derivative term amplifies it → jittery control signal
    s_noise = Slider(ax_noise, "Noise σ", 0.0, 0.5, valinit=0.0,
                     valstep=0.01, color="#E91E63")

    # Delay (in number of time-steps)
    #   0   → no delay
    #   >0  → phase lag → reduced phase margin → oscillation / instability
    #   Rule of thumb: delay > ~¼ of the dominant time-constant is dangerous
    s_delay = Slider(ax_delay, "Delay steps", 0, 50, valinit=0, valstep=1,
                     color="#9C27B0")

    # Saturation (symmetric actuator limit)
    #   Large → effectively unconstrained
    #   Small → controller cannot exert enough force → slow response,
    #           possible limit-cycle oscillations
    s_sat = Slider(ax_sat, "Saturation", 1.0, 200.0, valinit=100.0,
                   valstep=1.0, color="#795548")

    # ── Initial simulation & plot ─────────────────────────────────────────
    t, x, u, e, xm = simulate(
        kp=s_kp.val, kd=s_kd.val, dt=s_dt.val,
        noise_amp=s_noise.val, delay_steps=int(s_delay.val),
        saturation=s_sat.val,
    )

    # Position subplot
    (line_x,)  = ax_pos.plot(t, x, "b-", lw=1.8, label="True position")
    (line_xm,) = ax_pos.plot(t, xm, "c.", markersize=1, alpha=0.4,
                             label="Measured (noisy)")
    (line_sp,) = ax_pos.plot([t[0], t[-1]], [SETPOINT, SETPOINT], "r--",
                             lw=1, label="Setpoint")
    ax_pos.set_ylabel("Position x(t)")
    ax_pos.set_title("Plant Output", fontweight="bold")
    ax_pos.legend(loc="upper right", fontsize=8)
    ax_pos.grid(True, alpha=0.3)

    # Control signal subplot
    (line_u,) = ax_ctrl.plot(t, u, "g-", lw=1.2, label="Control u(t)")
    ax_ctrl.set_ylabel("Control u(t)")
    ax_ctrl.set_title("Control Signal", fontweight="bold")
    ax_ctrl.legend(loc="upper right", fontsize=8)
    ax_ctrl.grid(True, alpha=0.3)

    # Error subplot
    (line_e,) = ax_err.plot(t, e, "m-", lw=1.2, label="Error e(t)")
    ax_err.axhline(0, color="gray", ls="--", lw=0.8)
    ax_err.set_xlabel("Time [s]")
    ax_err.set_ylabel("Error e(t)")
    ax_err.set_title("Tracking Error", fontweight="bold")
    ax_err.legend(loc="upper right", fontsize=8)
    ax_err.grid(True, alpha=0.3)

    # ── Metrics annotation ────────────────────────────────────────────────

    def compute_metrics(t, x, u, e):
        """
        Compute a handful of classical performance metrics from the
        simulation data.

        Returns a formatted multi-line string for display.
        """
        # Overshoot: how far the response exceeds the setpoint (as %)
        peak = np.max(x)
        overshoot_pct = max(0.0, (peak - SETPOINT) / SETPOINT * 100)

        # Steady-state error: average error over the last 10 % of the sim
        tail = max(1, len(e) // 10)
        ss_error = np.mean(np.abs(e[-tail:]))

        # Rise time: time to first reach 90 % of setpoint (if it does)
        threshold = 0.9 * SETPOINT
        rise_indices = np.where(x >= threshold)[0]
        rise_time = t[rise_indices[0]] if len(rise_indices) > 0 else float("inf")

        # Settling time: last time the position is outside ±5 % of setpoint
        band = 0.05 * SETPOINT
        outside = np.where(np.abs(x - SETPOINT) > band)[0]
        settling_time = t[outside[-1]] if len(outside) > 0 else 0.0

        # Control effort RMS
        u_rms = np.sqrt(np.mean(u ** 2))

        # Detect instability (position diverges beyond 10× setpoint)
        is_unstable = np.any(np.abs(x) > 10 * abs(SETPOINT))

        # Compact single-line metrics string for the horizontal bar
        status = "⚠ UNSTABLE" if is_unstable else "✓ Stable"
        line = (
            f"{status}  │  "
            f"Overshoot: {overshoot_pct:.1f}%  │  "
            f"Rise(90%): {rise_time:.3f}s  │  "
            f"Settle(±5%): {settling_time:.3f}s  │  "
            f"SS err: {ss_error:.4f}  │  "
            f"Ctrl RMS: {u_rms:.2f}"
        )
        return line

    info_text = ax_info.text(
        0.5, 0.5, compute_metrics(t, x, u, e),
        transform=ax_info.transAxes,
        fontsize=10, verticalalignment="center", horizontalalignment="center",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e3f2fd", alpha=0.95,
                  edgecolor="#90caf9"),
    )

    # ── Update callback (called whenever any slider changes) ──────────────

    def update(val):
        """
        Re-run the simulation with current slider values and refresh all
        plot lines and the metrics text box.
        """
        # Read current slider values
        kp = s_kp.val
        kd = s_kd.val
        dt = s_dt.val
        noise_amp = s_noise.val
        delay_steps = int(s_delay.val)
        saturation = s_sat.val

        # Re-simulate
        t, x, u, e, xm = simulate(kp, kd, dt, noise_amp, delay_steps,
                                   saturation)

        # Update line data
        line_x.set_data(t, x)
        line_xm.set_data(t, xm)
        line_sp.set_data([t[0], t[-1]], [SETPOINT, SETPOINT])
        line_u.set_data(t, u)
        line_e.set_data(t, e)

        # Rescale axes to fit new data
        for ax, data_arrays in [
            (ax_pos, [x, xm]),
            (ax_ctrl, [u]),
            (ax_err, [e]),
        ]:
            ax.set_xlim(t[0], t[-1])
            all_data = np.concatenate(data_arrays)
            lo, hi = np.nanmin(all_data), np.nanmax(all_data)
            margin = max(0.1, (hi - lo) * 0.1)
            # Guard against inf / nan from unstable sims
            if np.isfinite(lo) and np.isfinite(hi):
                ax.set_ylim(lo - margin, hi + margin)
            else:
                ax.set_ylim(-10, 10)

        # Update metrics text
        info_text.set_text(compute_metrics(t, x, u, e))

        fig.canvas.draw_idle()

    # Connect every slider to the update function
    for slider in [s_kp, s_kd, s_dt, s_noise, s_delay, s_sat]:
        slider.on_changed(update)

    # ── Reset button (centered below sliders) ────────────────────────────
    ax_reset = fig.add_axes([0.43, 0.015, 0.14, 0.035])
    btn_reset = Button(ax_reset, "Reset All", color="#EEEEEE",
                       hovercolor="#BDBDBD")

    def reset(event):
        """Restore all sliders to their default values."""
        for slider in [s_kp, s_kd, s_dt, s_noise, s_delay, s_sat]:
            slider.reset()

    btn_reset.on_clicked(reset)

    # ── Show ──────────────────────────────────────────────────────────────
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Seed the RNG for reproducibility across runs (comment out for truly
    # random noise each time).
    np.random.seed(42)

    print("=" * 60)
    print("  PD Controller Playground")
    print("  Adjust the sliders to explore control-theory phenomena.")
    print("=" * 60)

    build_playground()
