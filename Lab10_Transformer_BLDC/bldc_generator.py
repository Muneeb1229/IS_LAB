#!/usr/bin/env python3
"""Generate a synthetic BLDC condition-monitoring sequence dataset.

Lab 10 copy of generate_bldc_synthetic_dataset.py. The ONLY change is that the
diagnostic delay band (min_lag, max_lag) is a parameter instead of the fixed
28..55 samples, for Experiment B. With the defaults it reproduces the supplied
bldc_synthetic_sequences.npz bit-for-bit.

This is a controlled teaching benchmark, NOT a validated physics-based motor model.
Each observation is 128 time steps x 4 synchronized, low-rate monitoring channels:
front/rear vibration envelopes, current deviation, and speed deviation.

Outputs: bldc_synthetic_sequences.npz with X, y, session_id, rpm, load,
         split indices, and metadata.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

SEQUENCE_LENGTH = 128
N_CHANNELS = 4
N_CLASSES = 3
WINDOWS_PER_SESSION = 8
SESSIONS_PER_CLASS = 300
SAMPLING_RATE_HZ = 100.0  # filtered/envelope features, NOT raw accelerometer waveform


def _pulse(length: int, centre: int, width: float, amplitude: float, kind: str) -> np.ndarray:
    t = np.arange(length, dtype=np.float32)
    u = t - float(centre)
    if kind == "vibration":
        # Positive envelope burst with a short damped tail.
        core = np.exp(-0.5 * (u / width) ** 2)
        tail = np.where(u >= 0, np.exp(-u / (2.7 * width)), 0.0)
        shape = 0.75 * core + 0.25 * tail
    elif kind == "current":
        # Smooth current excursion with a decaying recovery.
        shape = np.where(u >= 0, np.exp(-u / (3.2 * width)), 0.0)
        shape *= np.exp(-0.5 * (np.maximum(-u, 0) / width) ** 2)
    elif kind == "speed":
        # Slightly broader speed deviation.
        shape = np.exp(-0.5 * (u / (1.7 * width)) ** 2)
    else:
        raise ValueError(kind)
    return (amplitude * shape).astype(np.float32)


def _valid_positions(rng: np.random.Generator, label: int, min_lag: int = 28, max_lag: int = 55) -> list[int]:
    """Return [front, rear, current, speed] event centres.

    Labels encode only a long-range temporal relationship:
      0 healthy: no source-channel event precedes speed by 28..55 steps
      1 mechanical: one randomly selected vibration channel precedes speed
      2 electrical: current precedes speed
    Other event positions are nuisance/distractor events.
    """
    for _ in range(10000):
        pos = rng.integers(9, 119, size=4).tolist()
        # Ensure events are not piled on top of each other.
        if min(abs(pos[i] - pos[j]) for i in range(4) for j in range(i + 1, 4)) < 7:
            continue
        speed = pos[3]
        source_lags = [speed - pos[0], speed - pos[1], speed - pos[2]]
        if label == 0:
            if not any(min_lag <= lag <= max_lag for lag in source_lags):
                return pos
        elif label == 1:
            linked = int(rng.integers(0, 2))  # front or rear bearing vibration
            lag = int(rng.integers(min_lag, max_lag + 1))
            src = int(rng.integers(8, 119 - lag))
            speed = src + lag
            # Re-sample the two unlinked events away from the diagnostic lag band.
            other = 1 - linked
            current = 2
            pos = [0, 0, 0, speed]
            pos[linked] = src
            ok = True
            for ch in (other, current):
                candidates = [p for p in range(8, 120)
                              if abs(p - speed) >= 7
                              and not (min_lag <= speed - p <= max_lag)]
                if not candidates:
                    ok = False
                    break
                pos[ch] = int(rng.choice(candidates))
            if ok and len(set(pos)) == 4:
                return pos
        elif label == 2:
            lag = int(rng.integers(min_lag, max_lag + 1))
            src = int(rng.integers(8, 119 - lag))
            speed = src + lag
            pos = [0, 0, src, speed]
            ok = True
            for ch in (0, 1):
                candidates = [p for p in range(8, 120)
                              if abs(p - speed) >= 7
                              and not (min_lag <= speed - p <= max_lag)]
                if not candidates:
                    ok = False
                    break
                pos[ch] = int(rng.choice(candidates))
            if ok and len(set(pos)) == 4:
                return pos
    raise RuntimeError("Could not sample valid event positions")


def generate(seed: int = 20261213, sessions_per_class: int = SESSIONS_PER_CLASS,
             windows_per_session: int = WINDOWS_PER_SESSION, min_lag: int = 28, max_lag: int = 55):
    rng = np.random.default_rng(seed)
    X_list, y_list, sid_list, rpm_list, load_list = [], [], [], [], []
    session_counter = 0
    for label in range(N_CLASSES):
        for _ in range(sessions_per_class):
            session_counter += 1
            rpm = float(rng.uniform(900, 2400))
            load = float(rng.uniform(0.20, 0.80))
            # Session-specific but class-independent sensor nuisance parameters.
            noise_scale = rng.uniform(0.65, 1.05, size=N_CHANNELS).astype(np.float32)
            bias = rng.normal(0, 0.12, size=N_CHANNELS).astype(np.float32)
            phase = rng.uniform(0, 2*np.pi, size=N_CHANNELS)
            drift_amp = rng.uniform(0.03, 0.10, size=N_CHANNELS)
            for _w in range(windows_per_session):
                pos = _valid_positions(rng, label, min_lag, max_lag)
                t = np.arange(SEQUENCE_LENGTH, dtype=np.float32)
                # Four normalized low-rate monitoring channels.
                x = np.zeros((SEQUENCE_LENGTH, N_CHANNELS), dtype=np.float32)
                for ch in range(N_CHANNELS):
                    # Low-frequency operating variation; all parameters are randomized.
                    f1 = rng.uniform(0.7, 2.8)
                    f2 = rng.uniform(3.0, 8.0)
                    base = (drift_amp[ch] * np.sin(2*np.pi*f1*t/SAMPLING_RATE_HZ + phase[ch])
                            + 0.035 * np.sin(2*np.pi*f2*t/SAMPLING_RATE_HZ + phase[ch]/2))
                    base += bias[ch]
                    base += rng.normal(0, 0.11 * noise_scale[ch], size=SEQUENCE_LENGTH)
                    x[:, ch] = base

                # Main event in each channel. Shapes are channel-dependent but class-independent.
                widths = [1.7, 1.7, 2.4, 3.0]
                kinds = ["vibration", "vibration", "current", "speed"]
                for ch in range(N_CHANNELS):
                    amp = float(rng.uniform(1.75, 2.65) * noise_scale[ch])
                    sign = float(rng.choice([-1.0, 1.0])) if ch >= 2 else 1.0
                    x[:, ch] += sign * _pulse(SEQUENCE_LENGTH, pos[ch], widths[ch], amp, kinds[ch])
                    # Small distractor event: makes simple peak-counting less reliable.
                    dpos = int(rng.integers(8, 120))
                    while abs(dpos - pos[ch]) < 12:
                        dpos = int(rng.integers(8, 120))
                    damp = float(rng.uniform(0.25, 0.60) * noise_scale[ch])
                    x[:, ch] += _pulse(SEQUENCE_LENGTH, dpos, widths[ch] * 1.2, damp, kinds[ch])

                # Mild session-specific sensor gain and measurement noise.
                gain = rng.uniform(0.93, 1.07, size=N_CHANNELS).astype(np.float32)
                x *= gain[None, :]
                x += rng.normal(0, 0.025, size=x.shape).astype(np.float32)
                X_list.append(x)
                y_list.append(label)
                sid_list.append(session_counter)
                rpm_list.append(rpm)
                load_list.append(load)

    X = np.stack(X_list).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    session_id = np.asarray(sid_list, dtype=np.int64)
    rpm_arr = np.asarray(rpm_list, dtype=np.float32)
    load_arr = np.asarray(load_list, dtype=np.float32)

    # Split by session within each class; never split windows from one session.
    split_rng = np.random.default_rng(seed + 1)
    train_sessions, val_sessions, test_sessions = [], [], []
    for label in range(N_CLASSES):
        class_sids = np.unique(session_id[y == label])
        split_rng.shuffle(class_sids)
        n = len(class_sids)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))
        train_sessions.extend(class_sids[:n_train].tolist())
        val_sessions.extend(class_sids[n_train:n_train+n_val].tolist())
        test_sessions.extend(class_sids[n_train+n_val:].tolist())
    train_sessions = np.asarray(train_sessions, dtype=np.int64)
    val_sessions = np.asarray(val_sessions, dtype=np.int64)
    test_sessions = np.asarray(test_sessions, dtype=np.int64)
    train_idx = np.flatnonzero(np.isin(session_id, train_sessions))
    val_idx = np.flatnonzero(np.isin(session_id, val_sessions))
    test_idx = np.flatnonzero(np.isin(session_id, test_sessions))

    meta = {
        "description": "Synthetic teaching benchmark; not measured motor data or a validated physics model.",
        "seed": int(seed), "sampling_rate_hz": SAMPLING_RATE_HZ,
        "sequence_length": SEQUENCE_LENGTH, "channels": [
            "front_vibration_envelope", "rear_vibration_envelope",
            "motor_current_deviation", "speed_deviation"],
        "class_names": ["HEALTHY", "MECHANICAL_FAULT", "ELECTRICAL_FAULT"],
        "sessions_per_class": int(sessions_per_class),
        "windows_per_session": int(windows_per_session),
        "event_lag_range_steps": [int(min_lag), int(max_lag)],
        "split_rule": "recording-session-level, stratified by class; windows from a session stay together"
    }
    return X, y, session_id, rpm_arr, load_arr, train_idx, val_idx, test_idx, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--sessions-per-class", type=int, default=SESSIONS_PER_CLASS)
    ap.add_argument("--windows-per-session", type=int, default=WINDOWS_PER_SESSION)
    ap.add_argument("--min-lag", type=int, default=28, help="Experiment B: shortest source->speed delay (samples)")
    ap.add_argument("--max-lag", type=int, default=55, help="Experiment B: longest source->speed delay (samples)")
    ap.add_argument("--output", type=Path, default=Path("bldc_synthetic_sequences.npz"))
    args = ap.parse_args()
    X,y,sid,rpm,load,tr,va,te,meta = generate(args.seed,args.sessions_per_class,args.windows_per_session,
                                              args.min_lag,args.max_lag)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, X=X,y=y,session_id=sid,rpm=rpm,load=load,
                        train_idx=tr,val_idx=va,test_idx=te,
                        metadata_json=np.asarray(json.dumps(meta)))
    print(f"Saved {args.output}")
    print(f"X={X.shape}, y={y.shape}; split sizes: train={len(tr)}, val={len(va)}, test={len(te)}")
    print("Class counts:", {int(c): int(np.sum(y==c)) for c in np.unique(y)})
    print("Split session overlap:", len(set(sid[tr]) & set(sid[va])),
          len(set(sid[tr]) & set(sid[te])), len(set(sid[va]) & set(sid[te])))

if __name__ == "__main__":
    main()
