"""Controlled biomedical ECG noise generation and clearly labeled synthetic ECG helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal


def generate_baseline_wander(
    n_samples: int,
    fs: float,
    amp_range: Tuple[float, float] = (0.15, 0.45),
    freq_range: Tuple[float, float] = (0.05, 0.50),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate low-frequency respiratory/electrode baseline wander."""
    rng = rng or np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float64) / fs
    f1 = rng.uniform(freq_range[0], freq_range[1])
    f2 = rng.uniform(freq_range[0], freq_range[1])
    a1 = rng.uniform(amp_range[0], amp_range[1])
    a2 = a1 * rng.uniform(0.2, 0.5)
    p1 = rng.uniform(0.0, 2.0 * np.pi)
    p2 = rng.uniform(0.0, 2.0 * np.pi)
    wander = a1 * np.sin(2.0 * np.pi * f1 * t + p1) + a2 * np.sin(2.0 * np.pi * f2 * t + p2)
    return wander


def generate_powerline_interference(
    n_samples: int,
    fs: float,
    amp_range: Tuple[float, float] = (0.05, 0.25),
    freqs: Tuple[float, ...] = (50.0, 60.0),
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, float]:
    """Generate 50/60 Hz powerline interference with a small second harmonic."""
    rng = rng or np.random.default_rng()
    t = np.arange(n_samples, dtype=np.float64) / fs
    valid_freqs = [f for f in freqs if f < 0.48 * fs]
    pl_freq = float(rng.choice(valid_freqs)) if valid_freqs else float(min(freqs))
    amp = rng.uniform(amp_range[0], amp_range[1])
    phase = rng.uniform(0.0, 2.0 * np.pi)
    pl = amp * np.sin(2.0 * np.pi * pl_freq * t + phase)
    if 2.0 * pl_freq < 0.48 * fs:
        pl += 0.15 * amp * np.sin(2.0 * np.pi * (2.0 * pl_freq) * t + rng.uniform(0.0, 2.0 * np.pi))
    return pl, pl_freq


def generate_muscle_noise(
    n_samples: int,
    fs: float,
    std_range: Tuple[float, float] = (0.05, 0.20),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate realistic high-frequency EMG/muscle artifact plus sensor white noise."""
    rng = rng or np.random.default_rng()
    target_std = rng.uniform(std_range[0], std_range[1])
    white = rng.normal(0.0, 1.0, size=n_samples)

    nyq = 0.5 * fs
    low = min(20.0, 0.3 * nyq)
    high = min(150.0, 0.9 * nyq)
    if low < high and n_samples > 24:
        sos = sp_signal.butter(3, [low / nyq, high / nyq], btype="bandpass", output="sos")
        emg_band = sp_signal.sosfiltfilt(sos, white)
        combined = 0.75 * emg_band + 0.25 * white
    else:
        combined = white

    cur_std = float(np.std(combined))
    if cur_std > 1e-8:
        combined = combined * (target_std / cur_std)
    return combined


def add_composite_ecg_noise(
    clean_signal: np.ndarray,
    fs: float = 360.0,
    intensity: str = "medium",
    noise_cfg: Optional[Dict[str, Any]] = None,
    include_baseline: bool = True,
    include_powerline: bool = True,
    include_muscle: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Corrupt a clean ECG signal with realistic composite noise.

    Noise amplitudes are scaled relative to the clean signal standard deviation so
    SNR ranges remain physically meaningful regardless of recording scale.
    """
    rng = rng or np.random.default_rng()
    clean = np.asarray(clean_signal, dtype=np.float64)
    n_samples = len(clean)
    sig_std = float(np.std(clean))
    scale = sig_std if sig_std > 1e-6 else 1.0

    default_intensities = {
        "low": {"baseline_amp": (0.05, 0.20), "powerline_amp": (0.02, 0.10), "emg_std": (0.02, 0.08)},
        "medium": {"baseline_amp": (0.15, 0.45), "powerline_amp": (0.05, 0.25), "emg_std": (0.05, 0.20)},
        "high": {"baseline_amp": (0.30, 0.70), "powerline_amp": (0.15, 0.45), "emg_std": (0.12, 0.35)},
    }

    if intensity == "random":
        chosen_intensity = str(rng.choice(["low", "medium", "high"], p=[0.25, 0.50, 0.25]))
    else:
        chosen_intensity = intensity if intensity in default_intensities else "medium"

    if noise_cfg and "intensities" in noise_cfg and chosen_intensity in noise_cfg["intensities"]:
        preset = noise_cfg["intensities"][chosen_intensity]
        bl_range = tuple(preset["baseline_amp"])
        pl_range = tuple(preset["powerline_amp"])
        emg_range = tuple(preset["emg_std"])
        bl_freqs = tuple(noise_cfg.get("baseline_freq_hz", [0.05, 0.50]))
        pl_freqs = tuple(noise_cfg.get("powerline_freqs_hz", [50.0, 60.0]))
    else:
        preset = default_intensities[chosen_intensity]
        bl_range = preset["baseline_amp"]
        pl_range = preset["powerline_amp"]
        emg_range = preset["emg_std"]
        bl_freqs = (0.05, 0.50)
        pl_freqs = (50.0, 60.0)

    total_noise = np.zeros(n_samples, dtype=np.float64)
    pl_freq_used = None

    if include_baseline:
        bl = generate_baseline_wander(
            n_samples,
            fs=fs,
            amp_range=(bl_range[0] * scale, bl_range[1] * scale),
            freq_range=(bl_freqs[0], bl_freqs[1]),
            rng=rng,
        )
        total_noise += bl

    if include_powerline:
        pl, pl_freq_used = generate_powerline_interference(
            n_samples,
            fs=fs,
            amp_range=(pl_range[0] * scale, pl_range[1] * scale),
            freqs=pl_freqs,
            rng=rng,
        )
        total_noise += pl

    if include_muscle:
        emg = generate_muscle_noise(
            n_samples,
            fs=fs,
            std_range=(emg_range[0] * scale, emg_range[1] * scale),
            rng=rng,
        )
        total_noise += emg

    noisy = clean + total_noise
    noise_power = float(np.mean(total_noise ** 2)) + 1e-12
    clean_power = float(np.mean(clean ** 2)) + 1e-12
    input_snr_db = float(10.0 * np.log10(clean_power / noise_power))

    meta = {
        "intensity": chosen_intensity,
        "powerline_freq_hz": pl_freq_used,
        "input_snr_db": input_snr_db,
    }
    return noisy, total_noise, meta


def generate_synthetic_ecg_demo(
    duration_sec: float = 10.0,
    fs: float = 360.0,
    heart_rate: int = 72,
    noise_intensity: str = "medium",
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a clearly labeled synthetic ECG waveform for demonstration/testing ONLY.

    Never present this output as real clinical patient data.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_sec * fs))

    try:
        import neurokit2 as nk

        clean = nk.ecg_simulate(
            duration=duration_sec,
            sampling_rate=int(round(fs)),
            heart_rate=heart_rate,
            noise=0.0,
            random_state=seed,
        )
        clean = np.asarray(clean, dtype=np.float64)[:n_samples]
    except Exception:
        # Deterministic morphological P-QRS-T synthetic generator fallback
        t = np.arange(n_samples, dtype=np.float64) / fs
        rr = 60.0 / max(40, min(180, heart_rate))
        clean = np.zeros(n_samples, dtype=np.float64)
        beat_times = np.arange(0.35, duration_sec - 0.35, rr)
        for bt in beat_times:
            dt = t - bt
            p_wave = 0.12 * np.exp(-((dt + 0.16) ** 2) / (2 * 0.020 ** 2))
            q_wave = -0.15 * np.exp(-((dt + 0.035) ** 2) / (2 * 0.009 ** 2))
            r_wave = 1.15 * np.exp(-(dt ** 2) / (2 * 0.011 ** 2))
            s_wave = -0.28 * np.exp(-((dt - 0.035) ** 2) / (2 * 0.010 ** 2))
            t_wave = 0.30 * np.exp(-((dt - 0.24) ** 2) / (2 * 0.040 ** 2))
            clean += p_wave + q_wave + r_wave + s_wave + t_wave

    noisy, noise_vec, noise_meta = add_composite_ecg_noise(
        clean, fs=fs, intensity=noise_intensity, rng=rng
    )
    return {
        "is_synthetic": True,
        "label": "SYNTHETIC DEMO ECG (NOT REAL PATIENT DATA)",
        "fs": float(fs),
        "duration_sec": float(len(clean) / fs),
        "heart_rate": int(heart_rate),
        "clean_signal": clean,
        "noisy_signal": noisy,
        "noise_signal": noise_vec,
        "noise_meta": noise_meta,
    }

