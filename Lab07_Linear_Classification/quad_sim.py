"""
quad_sim.py
-----------
Kinematic teaching simulator for the quadcopter flight-mode recognition lab.

Generates complete flights made of randomly ordered STRAIGHT (label 0) and
GENTLE TURN (label 1) segments, following Section 2 of the lab manual.

NOTE: this is a kinematic teaching model, not a flight-dynamics model. It does
not simulate thrust, aerodynamics, motors or a flight controller.
"""

import numpy as np
import pandas as pd

G = 9.81
STATE_COLS = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
CLASS_NAMES = {0: "STRAIGHT", 1: "GENTLE TURN"}

# Default simulator settings (manual, Section 2.1 table)
SIM_CONFIG = dict(
    n_flights=50,
    dt=0.1,                    # s (10 Hz)
    flight_duration=(30.0, 45.0),
    n_segments=(4, 7),
    segment_duration=(3.0, 8.0),
    speed_range=(2.0, 5.0),    # m/s, same for both classes
    straight_omega=0.02,       # |omega| <= 0.02 rad/s
    turn_omega=(0.05, 0.20),   # |omega| range for gentle turns, random sign
    vz_std=0.03,               # m/s, same near-zero vz distribution for both classes
    altitude=(2.0, 8.0),       # m
    xy_range=(-50.0, 50.0),    # m, random initial x, y
    ramp=(0.5, 1.0),           # s, smooth mode-transition duration
    exclude_boundary=0.5,      # s, transition samples excluded on each side
)

# Optional measurement noise (std per group, Section 2.4)
NOISE_STD = dict(position=0.05, velocity=0.05, attitude=0.005, rate=0.01)
NOISE_GROUPS = dict(
    position=["x", "y", "z"],
    velocity=["vx", "vy", "vz"],
    attitude=["phi", "theta", "psi"],
    rate=["p", "q", "r"],
)


def wrap_pi(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _segment_durations(rng, total, cfg):
    """Choose a segment count and durations (each in [3, 8] s) that add up to `total`."""
    lo_d, hi_d = cfg["segment_duration"]
    n_min = max(cfg["n_segments"][0], int(np.ceil(total / hi_d)))
    n_max = min(cfg["n_segments"][1], int(np.floor(total / lo_d)))
    if n_min > n_max:
        raise ValueError("Flight duration incompatible with segment limits")
    while True:  # rejection sampling on a scaled Dirichlet
        n = rng.integers(n_min, n_max + 1)
        d = rng.dirichlet(np.ones(n)) * total
        if np.all(d >= lo_d) and np.all(d <= hi_d):
            return d


def _segment_modes(rng, n):
    """Random mode order; every flight must contain both classes."""
    while True:
        modes = rng.integers(0, 2, size=n)
        if 0 < modes.sum() < n:
            return modes


def _smooth_profile(t, boundaries, values, ramps):
    """Piecewise-constant command with cosine ramps of length ramps[i] centred on each boundary."""
    out = np.full_like(t, values[0], dtype=float)
    for i, tb in enumerate(boundaries):
        v0, v1, T = values[i], values[i + 1], ramps[i]
        s = np.clip((t - (tb - T / 2.0)) / T, 0.0, 1.0)
        w = 0.5 - 0.5 * np.cos(np.pi * s)          # smooth 0 -> 1
        out = out + (v1 - v0) * w
    return out


def generate_flight(rng, flight_id, cfg=SIM_CONFIG):
    """Simulate one flight. Returns a DataFrame with the full chronological trajectory."""
    dt = cfg["dt"]
    total = rng.uniform(*cfg["flight_duration"])
    durations = _segment_durations(rng, total, cfg)
    modes = _segment_modes(rng, len(durations))
    n = int(round(total / dt))
    t = np.arange(n) * dt
    edges = np.concatenate([[0.0], np.cumsum(durations)])
    boundaries = edges[1:-1]

    # Segment-level commands (same vh / vz distributions for both classes)
    omega_seg, vh_seg, vz_seg = [], [], []
    for m in modes:
        if m == 0:
            omega_seg.append(rng.uniform(-cfg["straight_omega"], cfg["straight_omega"]))
        else:
            omega_seg.append(rng.choice([-1.0, 1.0]) * rng.uniform(*cfg["turn_omega"]))
        vh_seg.append(rng.uniform(*cfg["speed_range"]))
        vz_seg.append(rng.normal(0.0, cfg["vz_std"]))
    ramps = rng.uniform(*cfg["ramp"], size=len(boundaries))

    omega = _smooth_profile(t, boundaries, omega_seg, ramps)
    vh = _smooth_profile(t, boundaries, vh_seg, ramps)
    vz = _smooth_profile(t, boundaries, vz_seg, ramps)

    # Kinematic integration (manual 2.2)
    psi_u = np.empty(n)                       # unwrapped heading
    x = np.empty(n); y = np.empty(n); z = np.empty(n)
    psi_u[0] = rng.uniform(-np.pi, np.pi)
    x[0], y[0] = rng.uniform(*cfg["xy_range"], size=2)
    z[0] = rng.uniform(*cfg["altitude"])
    for k in range(n - 1):
        psi_u[k + 1] = psi_u[k] + omega[k] * dt
    vx = vh * np.cos(psi_u)
    vy = vh * np.sin(psi_u)
    for k in range(n - 1):
        x[k + 1] = x[k] + vx[k] * dt
        y[k + 1] = y[k] + vy[k] * dt
        z[k + 1] = z[k] + vz[k] * dt

    phi = np.arctan(vh * omega / G)           # coordinated-turn bank, same sign as omega
    theta = np.arctan2(vz, vh)                # teaching convention, ~0
    # Angular rates from attitude derivatives: central differences inside, one-sided at ends
    p = np.gradient(phi, dt)
    q = np.gradient(theta, dt)
    r = np.gradient(psi_u, dt)                # use unwrapped psi so wrapping does not create spikes
    psi = wrap_pi(psi_u)

    # Labels from the commanded segment; flag transition samples near boundaries
    seg_idx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(modes) - 1)
    label = modes[seg_idx]
    if len(boundaries):
        dist = np.min(np.abs(t[:, None] - boundaries[None, :]), axis=1)
    else:
        dist = np.full(n, np.inf)
    keep = dist >= cfg["exclude_boundary"]

    df = pd.DataFrame(dict(x=x, y=y, z=z, vx=vx, vy=vy, vz=vz, phi=phi, theta=theta,
                           psi=psi, p=p, q=q, r=r))
    df["label"] = label.astype(int)
    df["flight_id"] = flight_id
    df["time"] = np.round(t, 3)
    df["segment"] = seg_idx          # bookkeeping for plots only, never a model input
    df["omega_cmd"] = omega          # bookkeeping for plots only
    df["keep"] = keep
    return df


def add_noise(df, rng, noise_std=NOISE_STD, scale=1.0):
    """Add zero-mean Gaussian noise per state group. Labels are untouched."""
    out = df.copy()
    for grp, cols in NOISE_GROUPS.items():
        out[cols] = out[cols].values + rng.normal(0.0, noise_std[grp] * scale, size=(len(out), len(cols)))
    return out


def generate_dataset(seed=42, cfg=SIM_CONFIG, noise_scale=0.0):
    """Generate all flights.

    Returns
    -------
    traj : full chronological trajectories (for plotting), all samples
    data : model dataset (transition samples removed), schema
           x,y,z,vx,vy,vz,phi,theta,psi,p,q,r,label,flight_id,time
    """
    rng = np.random.default_rng(seed)
    flights = [generate_flight(rng, fid, cfg) for fid in range(cfg["n_flights"])]
    traj = pd.concat(flights, ignore_index=True)
    if noise_scale > 0:
        traj_noisy = add_noise(traj, np.random.default_rng(seed + 1000), scale=noise_scale)
    else:
        traj_noisy = traj
    data = traj_noisy.loc[traj_noisy["keep"], STATE_COLS + ["label", "flight_id", "time"]]
    return traj, data.reset_index(drop=True)


def check_dataset(data):
    """Sanity checks listed in manual 2.5. Returns a dict of results (raises on failure)."""
    assert np.isfinite(data[STATE_COLS].values).all(), "non-finite values"
    assert set(data["label"].unique()) <= {0, 1}, "invalid labels"
    per_flight = data.groupby("flight_id")["label"].agg(["min", "max"])
    assert (per_flight["min"] == 0).all() and (per_flight["max"] == 1).all(), "a flight lacks a class"
    frac_turn = data["label"].mean()
    return dict(n_samples=len(data), n_flights=data["flight_id"].nunique(),
                turn_fraction=float(frac_turn), all_finite=True, both_classes_every_flight=True)


# ======================================================================
# Live simulation window:  python quad_sim.py  [--flight N] [--seed S]
# ======================================================================
def animate_flight(flight_id=0, seed=42, speed=4.0, save=None):
    """Open a matplotlib window that animates one simulated flight.

    Left: 3D trajectory coloured by mode (blue dashed = STRAIGHT, red = GENTLE TURN).
    Right: roll phi and yaw rate r over time, with the mode shaded.
    """
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.lines import Line2D

    rng = np.random.default_rng(seed)
    for fid in range(flight_id + 1):          # same flights as generate_dataset(seed)
        f = generate_flight(rng, fid)
    t, lab = f["time"].values, f["label"].values
    x, y, z = f["x"].values, f["y"].values, f["z"].values
    phi, r, psi = f["phi"].values, f["r"].values, f["psi"].values
    cs, ct = "#1f77b4", "#d62728"

    fig = plt.figure(figsize=(14, 7))
    fig.canvas.manager.set_window_title("Quadcopter flight-mode simulator")
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax_phi = fig.add_subplot(2, 2, 2)
    ax_r = fig.add_subplot(2, 2, 4, sharex=ax_phi)

    pad = 5
    ax3.set_xlim(x.min() - pad, x.max() + pad); ax3.set_ylim(y.min() - pad, y.max() + pad)
    ax3.set_zlim(0, max(10, z.max() + 2))
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.plot(x, y, np.zeros_like(z), color="0.85", lw=1)            # ground shadow of full path

    # one line object per segment so each keeps its mode colour
    seg_lines = []
    for s in np.unique(f["segment"].values):
        idx = np.where(f["segment"].values == s)[0]
        c, ls = (ct, "-") if lab[idx[0]] == 1 else (cs, "--")
        ln, = ax3.plot([], [], [], ls, color=c, lw=2.5)
        seg_lines.append((idx, ln))
    quad, = ax3.plot([], [], [], "ko", ms=9)
    heading, = ax3.plot([], [], [], "k-", lw=2)
    info = ax3.text2D(0.02, 0.95, "", transform=ax3.transAxes, fontsize=11,
                      bbox=dict(facecolor="white", alpha=0.8))
    ax3.legend(handles=[Line2D([], [], color=cs, ls="--", lw=2.5, label="STRAIGHT (0)"),
                        Line2D([], [], color=ct, lw=2.5, label="GENTLE TURN (1)")], loc="upper right")
    ax3.set_title(f"Flight {flight_id} (seed {seed}) - 3D trajectory")

    for ax, sig, name in [(ax_phi, phi, "roll phi [rad]"), (ax_r, r, "yaw rate r [rad/s]")]:
        for s in np.unique(f["segment"].values):
            idx = np.where(f["segment"].values == s)[0]
            ax.axvspan(t[idx[0]], t[idx[-1]], color=ct if lab[idx[0]] else cs, alpha=0.12)
        ax.plot(t, sig, color="0.85", lw=1)
        ax.set_ylabel(name); ax.grid(alpha=0.3)
        m = max(abs(sig).max() * 1.2, 1e-3); ax.set_ylim(-m, m)
    ax_phi.set_title("Shaded: blue = STRAIGHT, red = GENTLE TURN")
    ax_r.set_xlabel("time [s]"); ax_r.set_xlim(0, t[-1])
    phi_ln, = ax_phi.plot([], [], "k-", lw=1.8)
    r_ln, = ax_r.plot([], [], "k-", lw=1.8)
    phi_dot, = ax_phi.plot([], [], "ko"); r_dot, = ax_r.plot([], [], "ko")

    step = max(1, int(round(speed)))
    frames = range(0, len(t), step)

    def update(k):
        for idx, ln in seg_lines:
            j = idx[idx <= k]
            ln.set_data(x[j], y[j]); ln.set_3d_properties(z[j])
        quad.set_data([x[k]], [y[k]]); quad.set_3d_properties([z[k]])
        L = 8.0
        heading.set_data([x[k], x[k] + L * np.cos(psi[k])], [y[k], y[k] + L * np.sin(psi[k])])
        heading.set_3d_properties([z[k], z[k]])
        phi_ln.set_data(t[:k + 1], phi[:k + 1]); r_ln.set_data(t[:k + 1], r[:k + 1])
        phi_dot.set_data([t[k]], [phi[k]]); r_dot.set_data([t[k]], [r[k]])
        info.set_text(f"t = {t[k]:5.1f} s   mode: {CLASS_NAMES[lab[k]]}\n"
                      f"phi = {np.degrees(phi[k]):+5.2f} deg   r = {r[k]:+.3f} rad/s")
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=False, repeat=True)
    fig.tight_layout()
    if save:
        anim.save(save, writer="pillow", fps=25)
        print(f"saved {save}")
    else:
        plt.show()
    return anim


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Animate one simulated quadcopter flight.")
    ap.add_argument("--flight", type=int, default=0, help="flight id (0-49, same as the dataset)")
    ap.add_argument("--seed", type=int, default=42, help="simulator seed (run_lab.py uses 42)")
    ap.add_argument("--speed", type=float, default=4.0, help="samples advanced per frame (higher = faster)")
    ap.add_argument("--save", default=None, help="save as GIF instead of opening a window, e.g. flight.gif")
    a = ap.parse_args()
    animate_flight(a.flight, a.seed, a.speed, a.save)
