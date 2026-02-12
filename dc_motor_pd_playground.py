"""
=============================================================================
Armature-Controlled DC Motor — PD Controller Playground
=============================================================================

This script simulates a PD speed/position controller for an armature-
controlled DC motor and lets you interactively explore how controller
gains and real-world imperfections affect performance.

=============================================================================
MOTOR MODEL (armature-controlled DC motor)
=============================================================================

The standard armature-controlled DC motor has two coupled differential
equations — one electrical (armature circuit) and one mechanical (rotor).

Electrical (armature circuit):
    L_a * di_a/dt = V_a - R_a * i_a - K_b * omega

    V_a     : armature voltage [V]  — this is our control input
    i_a     : armature current [A]
    R_a     : armature resistance [Ω]
    L_a     : armature inductance [H]
    K_b     : back-EMF constant [V·s/rad]  — the spinning rotor generates
              a voltage that opposes the applied voltage (Lenz's law)
    omega   : angular velocity of the rotor [rad/s]

Mechanical (rotor dynamics):
    J * d(omega)/dt = K_t * i_a - B * omega - T_load

    J       : rotor moment of inertia [kg·m²]
    K_t     : torque constant [N·m/A]  — current produces torque
    B       : viscous friction coefficient [N·m·s/rad]
    T_load  : external load torque [N·m]  (constant disturbance)
    omega   : angular velocity [rad/s]

Position (angle):
    d(theta)/dt = omega

    theta   : shaft angle [rad]

State vector:  [i_a, omega, theta]
Control input: V_a  (armature voltage, output of the PD controller)

The PD controller drives the shaft angle theta toward a setpoint:
    e(t)     = theta_setpoint - theta_measured
    V_a(t)   = clamp( Kp * e(t) + Kd * de/dt , -V_max, +V_max )

where theta_measured = theta_true + noise, and the clamp models the
power supply voltage limit (saturation).

=============================================================================
KEY PHENOMENA TO OBSERVE
=============================================================================

● Electrical time constant  τ_e = L_a / R_a
  — Fast pole; with small L_a the current responds almost instantly.
    Increase L_a to see current lag and its effect on torque delivery.

● Mechanical time constant  τ_m = J / B
  — Slow pole; governs how quickly the rotor accelerates.

● Back-EMF coupling
  — As the motor speeds up, K_b * omega opposes V_a, naturally limiting
    the current and thus the torque.  This is a built-in negative feedback
    inside the plant itself.

● Load torque (disturbance rejection)
  — A constant T_load acts like a step disturbance.  PD control alone
    cannot fully reject it (no integrator → steady-state error in angle).

● Noise amplification
  — Derivative gain Kd amplifies sensor noise on theta, producing a
    noisy V_a which in turn creates noisy current and torque ripple.

● Voltage saturation
  — Real power supplies have a maximum voltage.  Clipping V_a limits
    the maximum current and torque, slowing the response and potentially
    causing limit-cycle oscillations.

● Transport delay
  — Models PWM computation delay, communication latency, or sensor
    processing lag.  Adds phase and can destabilise the loop.

=============================================================================
Usage:
    python dc_motor_pd_playground.py

Requirements:
    numpy, matplotlib
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from collections import deque

# ─────────────────────────────────────────────────────────────────────────────
# Default motor parameters (typical small DC motor)
# ─────────────────────────────────────────────────────────────────────────────

# Electrical parameters
R_A = 1.0        # [Ω]     armature resistance
L_A = 0.01       # [H]     armature inductance (small → fast electrical pole)
K_T = 0.1        # [N·m/A] torque constant
K_B = 0.1        # [V·s/rad] back-EMF constant (often K_b ≈ K_t for SI units)

# Mechanical parameters
J = 0.01         # [kg·m²] rotor inertia
B_FRIC = 0.001   # [N·m·s/rad] viscous friction

# Reference / setpoint
THETA_SP = np.pi  # [rad] target shaft angle (180°, i.e. half turn)

# Simulation horizon
T_FINAL = 5.0     # [s]


# ─────────────────────────────────────────────────────────────────────────────
# Simulation engine
# ─────────────────────────────────────────────────────────────────────────────

def simulate(kp, kd, dt, noise_amp, delay_steps, v_max, t_load, la):
    """
    Run a discrete-time PD position-control loop on the DC motor model.

    Parameters
    ----------
    kp : float
        Proportional gain [V/rad].
    kd : float
        Derivative gain [V·s/rad].
    dt : float
        Controller / integration time-step [s].
    noise_amp : float
        Std dev of Gaussian noise on the angle measurement [rad].
    delay_steps : int
        Pure transport delay on the control voltage [samples].
    v_max : float
        Symmetric voltage saturation limit [V].
    t_load : float
        Constant external load torque [N·m] (disturbance).
    la : float
        Armature inductance [H] — exposed as a slider so you can see
        the effect of the electrical time constant.

    Returns
    -------
    t_arr      : ndarray  — time [s]
    theta_arr  : ndarray  — true shaft angle [rad]
    omega_arr  : ndarray  — angular velocity [rad/s]
    ia_arr     : ndarray  — armature current [A]
    va_arr     : ndarray  — applied armature voltage [V]
    e_arr      : ndarray  — tracking error [rad]
    thetam_arr : ndarray  — measured (noisy) angle [rad]
    """

    n_steps = int(T_FINAL / dt)

    # ── State variables ──────────────────────────────────────────────────
    i_a   = 0.0    # armature current [A]
    omega = 0.0    # angular velocity [rad/s]
    theta = 0.0    # shaft angle [rad]

    # ── Controller memory ────────────────────────────────────────────────
    prev_error = 0.0

    # ── Delay buffer ─────────────────────────────────────────────────────
    # Models the time it takes for the computed voltage command to actually
    # reach the motor driver (PWM update latency, communication delay, etc.)
    delay_buffer = deque([0.0] * max(delay_steps, 1),
                         maxlen=max(delay_steps, 1))

    # ── Storage ──────────────────────────────────────────────────────────
    t_arr      = np.zeros(n_steps)
    theta_arr  = np.zeros(n_steps)
    omega_arr  = np.zeros(n_steps)
    ia_arr     = np.zeros(n_steps)
    va_arr     = np.zeros(n_steps)
    e_arr      = np.zeros(n_steps)
    thetam_arr = np.zeros(n_steps)

    for i in range(n_steps):
        t = i * dt

        # ── 1. SENSOR: measure shaft angle with noise ────────────────────
        # Real encoders / resolvers have quantisation noise and electrical
        # interference.  Adding noise here lets you see how the derivative
        # term (Kd * de/dt) amplifies it into voltage ripple.
        noise = np.random.normal(0, noise_amp) if noise_amp > 0 else 0.0
        theta_measured = theta + noise

        # ── 2. PD CONTROLLER ─────────────────────────────────────────────
        # Error = desired angle − measured angle
        error = THETA_SP - theta_measured

        # Numerical derivative of the error (backward difference).
        # This approximates d(error)/dt.  With noisy measurements the
        # finite difference amplifies high-frequency noise — a fundamental
        # trade-off of derivative action.
        d_error = (error - prev_error) / dt
        prev_error = error

        # Control law: voltage command
        v_raw = kp * error + kd * d_error

        # ── 3. VOLTAGE SATURATION ────────────────────────────────────────
        # The power supply / H-bridge driver can only output ±V_max.
        # Clipping the voltage limits the maximum current (and thus torque)
        # the motor can produce.  This is the most common nonlinearity in
        # motor drives.
        v_clamped = np.clip(v_raw, -v_max, v_max)

        # ── 4. TRANSPORT DELAY ───────────────────────────────────────────
        delay_buffer.append(v_clamped)
        v_applied = delay_buffer[0] if delay_steps > 0 else v_clamped

        # ── 5. PLANT DYNAMICS (forward Euler) ────────────────────────────

        # Electrical equation:
        #   L_a * di_a/dt = V_a - R_a * i_a - K_b * omega
        #
        # The back-EMF term (K_b * omega) is key: as the motor spins faster,
        # this voltage opposes the applied voltage, reducing the net voltage
        # across the resistance and thus limiting the current.  This is the
        # motor's own internal negative feedback.
        di_a = (v_applied - R_A * i_a - K_B * omega) / la
        i_a += di_a * dt

        # Mechanical equation:
        #   J * d(omega)/dt = K_t * i_a - B * omega - T_load
        #
        # The motor torque (K_t * i_a) accelerates the rotor.
        # Viscous friction (B * omega) and the external load torque (T_load)
        # oppose the motion.  T_load is a constant disturbance — since PD
        # has no integral term, the controller cannot fully reject it,
        # leaving a steady-state angle error.
        d_omega = (K_T * i_a - B_FRIC * omega - t_load) / J
        omega += d_omega * dt

        # Angle is simply the integral of angular velocity.
        theta += omega * dt

        # ── 6. RECORD ───────────────────────────────────────────────────
        t_arr[i]      = t
        theta_arr[i]  = theta
        omega_arr[i]  = omega
        ia_arr[i]     = i_a
        va_arr[i]     = v_applied
        e_arr[i]      = error
        thetam_arr[i] = theta_measured

    return t_arr, theta_arr, omega_arr, ia_arr, va_arr, e_arr, thetam_arr


# ─────────────────────────────────────────────────────────────────────────────
# Interactive playground
# ─────────────────────────────────────────────────────────────────────────────

def build_playground():
    """
    Build the interactive figure with four subplots and eight sliders.

    Subplots
    --------
    1. Shaft angle θ(t) vs time — true angle, noisy measurement, setpoint
    2. Angular velocity ω(t) vs time
    3. Armature current i_a(t) vs time — shows torque production & noise
    4. Applied voltage V_a(t) vs time — shows saturation clipping & noise

    Sliders
    -------
    Kp, Kd, dt, Noise, Delay, V_max (saturation), T_load, L_a (inductance)
    """

    # ── Figure layout ────────────────────────────────────────────────────
    #   Top     (y 0.38–0.97) : 4 stacked plots, full width
    #   Middle  (y 0.30–0.36) : metrics bar
    #   Bottom  (y 0.03–0.27) : 8 sliders in 2 columns × 4 rows + buttons
    fig = plt.figure(figsize=(14, 11))
    fig.canvas.manager.set_window_title(
        "DC Motor PD Controller Playground")
    fig.patch.set_facecolor("#fafafa")

    pl = 0.08   # plot left
    pw = 0.88   # plot width

    ax_theta = fig.add_axes([pl, 0.76, pw, 0.20])   # angle
    ax_omega = fig.add_axes([pl, 0.59, pw, 0.14])   # velocity
    ax_ia    = fig.add_axes([pl, 0.45, pw, 0.11])   # current
    ax_va    = fig.add_axes([pl, 0.33, pw, 0.09])   # voltage

    # Metrics bar
    ax_info = fig.add_axes([pl, 0.26, pw, 0.05])
    ax_info.axis("off")

    # Sliders: 2 columns × 4 rows
    sw = 0.34;  sh = 0.016
    c1 = 0.10;  c2 = 0.56
    ry = [0.20, 0.16, 0.12, 0.08]

    ax_kp    = fig.add_axes([c1, ry[0], sw, sh])
    ax_kd    = fig.add_axes([c2, ry[0], sw, sh])
    ax_dt    = fig.add_axes([c1, ry[1], sw, sh])
    ax_noise = fig.add_axes([c2, ry[1], sw, sh])
    ax_delay = fig.add_axes([c1, ry[2], sw, sh])
    ax_vmax  = fig.add_axes([c2, ry[2], sw, sh])
    ax_tload = fig.add_axes([c1, ry[3], sw, sh])
    ax_la    = fig.add_axes([c2, ry[3], sw, sh])

    # ── Create sliders ──────────────────────────────────────────────────

    # Kp: proportional gain [V/rad]
    #   Higher Kp → faster angle response, but more overshoot.
    #   Too high → oscillation or instability (especially with delay).
    s_kp = Slider(ax_kp, "Kp [V/rad]", 0, 100, valinit=20,
                  valstep=0.5, color="#2196F3")

    # Kd: derivative gain [V·s/rad]
    #   Adds damping to reduce overshoot.
    #   Too high → amplifies sensor noise into voltage ripple.
    s_kd = Slider(ax_kd, "Kd [V·s/rad]", 0, 5, valinit=0.5,
                  valstep=0.05, color="#4CAF50")

    # dt: sampling / integration period [s]
    #   Smaller → more accurate, but more computation.
    #   Larger  → coarser derivative estimate, possible instability.
    s_dt = Slider(ax_dt, "dt [s]", 0.0001, 0.01, valinit=0.001,
                  valstep=0.0001, color="#FF9800")

    # Noise: std dev of angle measurement noise [rad]
    #   Models encoder quantisation, EMI, etc.
    s_noise = Slider(ax_noise, "Noise σ [rad]", 0, 0.2, valinit=0,
                     valstep=0.005, color="#E91E63")

    # Delay: transport delay [samples]
    #   Models PWM update lag, communication latency.
    s_delay = Slider(ax_delay, "Delay [steps]", 0, 100, valinit=0,
                     valstep=1, color="#9C27B0")

    # V_max: voltage saturation [V]
    #   Models power supply limit / H-bridge max output.
    #   Lower → less torque authority → slower, possible limit cycles.
    s_vmax = Slider(ax_vmax, "V_max [V]", 1, 100, valinit=24,
                    valstep=1, color="#795548")

    # T_load: constant load torque [N·m]
    #   Acts as a step disturbance.  PD cannot fully reject it
    #   (no integrator) → observe steady-state angle error.
    s_tload = Slider(ax_tload, "T_load [N·m]", 0, 0.5, valinit=0,
                     valstep=0.01, color="#607D8B")

    # L_a: armature inductance [H]
    #   Small L_a → fast electrical response (current tracks voltage).
    #   Large L_a → sluggish current build-up, delayed torque, possible
    #   oscillation due to the extra electrical pole.
    s_la = Slider(ax_la, "L_a [H]", 0.001, 0.5, valinit=0.01,
                  valstep=0.001, color="#00BCD4")

    # ── Initial simulation ──────────────────────────────────────────────
    np.random.seed(42)
    t, theta, omega, ia, va, e, thetam = simulate(
        kp=s_kp.val, kd=s_kd.val, dt=s_dt.val,
        noise_amp=s_noise.val, delay_steps=int(s_delay.val),
        v_max=s_vmax.val, t_load=s_tload.val, la=s_la.val,
    )

    # ── Plot: shaft angle θ(t) ──────────────────────────────────────────
    (ln_theta,)  = ax_theta.plot(t, np.degrees(theta), "b-", lw=1.5,
                                 label="θ true [°]")
    (ln_thetam,) = ax_theta.plot(t, np.degrees(thetam), "c.", ms=1,
                                 alpha=0.3, label="θ measured")
    ax_theta.axhline(np.degrees(THETA_SP), color="r", ls="--", lw=1,
                     label="Setpoint")
    ax_theta.set_ylabel("Angle [°]")
    ax_theta.set_title("Shaft Angle θ(t)", fontweight="bold", fontsize=10)
    ax_theta.legend(loc="lower right", fontsize=7)
    ax_theta.grid(True, alpha=0.3)

    # ── Plot: angular velocity ω(t) ─────────────────────────────────────
    (ln_omega,) = ax_omega.plot(t, omega, "tab:orange", lw=1.2,
                                label="ω [rad/s]")
    ax_omega.axhline(0, color="gray", ls="--", lw=0.6)
    ax_omega.set_ylabel("ω [rad/s]")
    ax_omega.set_title("Angular Velocity ω(t)", fontweight="bold",
                       fontsize=10)
    ax_omega.legend(loc="upper right", fontsize=7)
    ax_omega.grid(True, alpha=0.3)

    # ── Plot: armature current i_a(t) ───────────────────────────────────
    # The current is directly proportional to motor torque (τ = K_t * i_a).
    # Noisy voltage → noisy current → torque ripple on the shaft.
    (ln_ia,) = ax_ia.plot(t, ia, "tab:red", lw=1, label="i_a [A]")
    ax_ia.axhline(0, color="gray", ls="--", lw=0.6)
    ax_ia.set_ylabel("Current [A]")
    ax_ia.set_title("Armature Current i_a(t)", fontweight="bold",
                    fontsize=10)
    ax_ia.legend(loc="upper right", fontsize=7)
    ax_ia.grid(True, alpha=0.3)

    # ── Plot: applied voltage V_a(t) ────────────────────────────────────
    # Look for flat tops/bottoms when the voltage hits ±V_max — that's
    # saturation.  Also look for high-frequency jitter when noise is on.
    (ln_va,) = ax_va.plot(t, va, "tab:purple", lw=1, label="V_a [V]")
    ax_va.axhline(0, color="gray", ls="--", lw=0.6)
    ax_va.set_xlabel("Time [s]")
    ax_va.set_ylabel("Voltage [V]")
    ax_va.set_title("Applied Voltage V_a(t)", fontweight="bold",
                    fontsize=10)
    ax_va.legend(loc="upper right", fontsize=7)
    ax_va.grid(True, alpha=0.3)

    # ── Metrics bar ─────────────────────────────────────────────────────

    def compute_metrics(t, theta, omega, ia, va, e):
        """Compute performance metrics for the DC motor response."""
        theta_deg = np.degrees(theta)
        sp_deg = np.degrees(THETA_SP)

        # Overshoot
        peak = np.max(theta_deg)
        overshoot = max(0.0, (peak - sp_deg) / sp_deg * 100)

        # Rise time: time to first reach 90 % of setpoint
        idx90 = np.where(theta_deg >= 0.9 * sp_deg)[0]
        rise = t[idx90[0]] if len(idx90) > 0 else float("inf")

        # Settling time: last time outside ±5 % band
        band = np.where(np.abs(theta_deg - sp_deg) > 0.05 * sp_deg)[0]
        settle = t[band[-1]] if len(band) > 0 else 0.0

        # Steady-state error (last 10 %)
        tail = max(1, len(e) // 10)
        ss_err = np.mean(np.abs(np.degrees(e[-tail:])))

        # Peak current (indicates torque demand)
        peak_ia = np.max(np.abs(ia))

        # Detect instability
        unstable = np.any(np.abs(theta) > 20 * abs(THETA_SP))
        tag = "UNSTABLE" if unstable else "Stable"

        return (f"{tag}  |  Overshoot: {overshoot:.1f}%  |  "
                f"Rise(90%): {rise:.4f}s  |  Settle(5%): {settle:.4f}s  |  "
                f"SS err: {ss_err:.3f}°  |  Peak |i_a|: {peak_ia:.2f} A")

    info_text = ax_info.text(
        0.5, 0.5,
        compute_metrics(t, theta, omega, ia, va, e),
        transform=ax_info.transAxes, fontsize=9.5,
        va="center", ha="center", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#e8f5e9",
                  edgecolor="#a5d6a7", alpha=0.95))

    # ── Update callback ─────────────────────────────────────────────────

    def update(val):
        np.random.seed(42)
        t, theta, omega, ia, va, e, thetam = simulate(
            kp=s_kp.val, kd=s_kd.val, dt=s_dt.val,
            noise_amp=s_noise.val, delay_steps=int(s_delay.val),
            v_max=s_vmax.val, t_load=s_tload.val, la=s_la.val,
        )

        # Update line data
        ln_theta.set_data(t, np.degrees(theta))
        ln_thetam.set_data(t, np.degrees(thetam))
        ln_omega.set_data(t, omega)
        ln_ia.set_data(t, ia)
        ln_va.set_data(t, va)

        # Rescale axes
        for ax, arrs in [
            (ax_theta, [np.degrees(theta), np.degrees(thetam)]),
            (ax_omega, [omega]),
            (ax_ia,    [ia]),
            (ax_va,    [va]),
        ]:
            ax.set_xlim(t[0], t[-1])
            d = np.concatenate(arrs)
            lo, hi = np.nanmin(d), np.nanmax(d)
            margin = max(0.1, (hi - lo) * 0.1)
            if np.isfinite(lo) and np.isfinite(hi):
                ax.set_ylim(lo - margin, hi + margin)
            else:
                ax.set_ylim(-10, 10)

        info_text.set_text(compute_metrics(t, theta, omega, ia, va, e))
        fig.canvas.draw_idle()

    for s in [s_kp, s_kd, s_dt, s_noise, s_delay, s_vmax, s_tload, s_la]:
        s.on_changed(update)

    # ── Reset button ────────────────────────────────────────────────────
    ax_reset = fig.add_axes([0.43, 0.025, 0.14, 0.035])
    btn_reset = Button(ax_reset, "Reset All", color="#EEEEEE",
                       hovercolor="#BDBDBD")

    def reset(event):
        for s in [s_kp, s_kd, s_dt, s_noise, s_delay, s_vmax, s_tload, s_la]:
            s.reset()

    btn_reset.on_clicked(reset)

    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  DC Motor PD Controller Playground")
    print("  Adjust sliders to explore motor control phenomena.")
    print("=" * 60)

    build_playground()
