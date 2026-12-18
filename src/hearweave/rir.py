"""3-D Allen-Berkley Image-Source Method (ISM) room impulse response simulator.

Generates phase-accurate multichannel Room Impulse Responses (RIRs) for wearable
microphone arrays inside shoebox rooms with configurable RT60, using vectorized
mirror-image enumeration and Hann-windowed fractional-sample sinc interpolation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import fftconvolve

from .geometry import ArrayGeometry

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RoomConfig:
    """Rectangular shoebox room parameters for Image-Source simulation."""

    dimensions_m: tuple[float, float, float]
    rt60_s: float
    sound_speed_m_s: float = 343.0

    def __post_init__(self) -> None:
        dims = tuple(float(v) for v in self.dimensions_m)
        if len(dims) != 3 or any(v <= 0 or not np.isfinite(v) for v in dims):
            raise ValueError("dimensions_m must be three positive finite lengths (Lx, Ly, Lz)")
        if self.rt60_s < 0 or not np.isfinite(self.rt60_s):
            raise ValueError("rt60_s must be finite and non-negative")
        if self.sound_speed_m_s <= 0 or not np.isfinite(self.sound_speed_m_s):
            raise ValueError("sound_speed_m_s must be positive and finite")
        object.__setattr__(self, "dimensions_m", dims)

    @property
    def volume_m3(self) -> float:
        lx, ly, lz = self.dimensions_m
        return lx * ly * lz

    @property
    def surface_area_m2(self) -> float:
        lx, ly, lz = self.dimensions_m
        return 2.0 * (lx * ly + ly * lz + lz * lx)

    @property
    def wall_reflection_coeff(self) -> float:
        """Uniform wall reflection coefficient derived via Sabine's equation."""
        if self.rt60_s == 0.0:
            return 0.0
        absorption = 0.161 * self.volume_m3 / (self.surface_area_m2 * self.rt60_s)
        absorption = float(np.clip(absorption, 0.01, 0.999))
        return float(np.sqrt(1.0 - absorption))


def _validate_point_in_room(point: ArrayLike, room: RoomConfig, name: str) -> FloatArray:
    arr = np.asarray(point, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-D coordinate")
    dims = np.asarray(room.dimensions_m, dtype=float)
    if np.any(arr <= 0.0) or np.any(arr >= dims):
        raise ValueError(f"{name} must lie strictly inside room dimensions {room.dimensions_m}")
    return arr


def _enumerate_image_sources(
    source_pos: FloatArray,
    room: RoomConfig,
    max_order: int,
) -> tuple[FloatArray, FloatArray]:
    """Return image positions [N, 3] and reflection gains [N] up to ``max_order``."""
    lx, ly, lz = room.dimensions_m
    sx, sy, sz = source_pos
    beta = room.wall_reflection_coeff

    positions = []
    gains = []
    for nx in range(-max_order, max_order + 1):
        rem_y = max_order - abs(nx)
        for ny in range(-rem_y, rem_y + 1):
            rem_z = rem_y - abs(ny)
            for nz in range(-rem_z, rem_z + 1):
                order = abs(nx) + abs(ny) + abs(nz)
                if order > 0 and beta == 0.0:
                    continue
                px = (2 * nx + 1) * lx - sx if (nx % 2 != 0) else 2 * nx * lx + sx
                py = (2 * ny + 1) * ly - sy if (ny % 2 != 0) else 2 * ny * ly + sy
                pz = (2 * nz + 1) * lz - sz if (nz % 2 != 0) else 2 * nz * lz + sz
                positions.append((px, py, pz))
                gains.append(beta**order)

    return np.asarray(positions, dtype=float), np.asarray(gains, dtype=float)


def generate_ism_rir(
    geometry: ArrayGeometry,
    room: RoomConfig,
    source_pos_m: ArrayLike,
    array_center_m: ArrayLike,
    sample_rate_hz: int,
    *,
    max_order: int = 6,
    rir_length_samples: int | None = None,
    sinc_half_width: int = 16,
) -> FloatArray:
    """Compute multichannel room impulse responses of shape ``(microphones, length)``."""
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if max_order < 0:
        raise ValueError("max_order must be non-negative")

    src = _validate_point_in_room(source_pos_m, room, "source_pos_m")
    center = _validate_point_in_room(array_center_m, room, "array_center_m")
    mic_positions = geometry.centered_positions_m + center[None, :]
    dims = np.asarray(room.dimensions_m, dtype=float)
    if np.any(mic_positions <= 0.0) or np.any(mic_positions >= dims[None, :]):
        raise ValueError("all microphone coordinates must lie inside the room")

    img_pos, img_gains = _enumerate_image_sources(src, room, max_order)
    # Distances: [M, N_images]
    diffs = mic_positions[:, None, :] - img_pos[None, :, :]
    distances = np.linalg.norm(diffs, axis=-1)
    delays_samples = distances * (sample_rate_hz / room.sound_speed_m_s)
    amplitudes = img_gains[None, :] / (4.0 * np.pi * np.maximum(distances, 1e-3))

    if rir_length_samples is None:
        tail = int(np.ceil(max(room.rt60_s, 0.05) * sample_rate_hz))
        max_delay = int(np.ceil(float(delays_samples.max()))) + sinc_half_width + 8
        rir_length_samples = max(tail, max_delay)

    rir = np.zeros((geometry.microphone_count, rir_length_samples), dtype=float)
    offsets = np.arange(-sinc_half_width, sinc_half_width + 1, dtype=float)

    for m in range(geometry.microphone_count):
        for delay, amp in zip(delays_samples[m], amplitudes[m], strict=True):
            if abs(amp) < 1e-9:
                continue
            center_idx = int(np.round(delay))
            idx = center_idx + offsets.astype(int)
            valid = (idx >= 0) & (idx < rir_length_samples)
            if not np.any(valid):
                continue
            dt = idx[valid] - delay
            window = 0.5 * (1.0 + np.cos(np.pi * dt / (sinc_half_width + 1.0)))
            rir[m, idx[valid]] += amp * np.sinc(dt) * window

    # Normalize by peak direct-path amplitude so unit-gain scenes remain well-scaled
    peak = float(np.max(np.abs(rir)))
    if peak > 0:
        rir /= peak
    return rir


def direct_to_reverberant_ratio_db(
    rir: ArrayLike,
    sample_rate_hz: int,
    *,
    direct_window_ms: float = 2.5,
) -> float:
    """Compute mean Direct-to-Reverberant Ratio (DRR) in dB across channels."""
    arr = np.asarray(rir, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("rir must be 1-D or 2-D with non-empty time axis")
    half_win = max(1, int(round(direct_window_ms * 1e-3 * sample_rate_hz)))
    drrs = []
    for ch in arr:
        peak_idx = int(np.argmax(np.abs(ch)))
        lo = max(0, peak_idx - half_win)
        hi = min(ch.size, peak_idx + half_win + 1)
        direct_energy = float(np.sum(ch[lo:hi] ** 2))
        total_energy = float(np.sum(ch**2))
        reverb_energy = max(total_energy - direct_energy, 1e-18)
        drrs.append(10.0 * np.log10(max(direct_energy, 1e-18) / reverb_energy))
    return float(np.mean(drrs))


def simulate_reverberant_scene(
    source: ArrayLike,
    geometry: ArrayGeometry,
    room: RoomConfig,
    source_pos_m: ArrayLike,
    array_center_m: ArrayLike,
    sample_rate_hz: int,
    *,
    snr_db: float | None = None,
    max_order: int = 6,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Convolve a mono source with 3-D ISM multichannel RIRs and optional noise."""
    mono = np.asarray(source, dtype=float)
    if mono.ndim != 1 or mono.size == 0:
        raise ValueError("source must be a non-empty 1-D signal")
    rir = generate_ism_rir(
        geometry,
        room,
        source_pos_m,
        array_center_m,
        sample_rate_hz,
        max_order=max_order,
    )
    channels = np.vstack([fftconvolve(mono, rir[m])[: mono.size] for m in range(rir.shape[0])])
    if snr_db is not None:
        generator = rng if rng is not None else np.random.default_rng()
        sig_power = float(np.mean(channels**2))
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noise_std = np.sqrt(max(noise_power, 1e-18))
        channels = channels + generator.normal(0.0, noise_std, size=channels.shape)
    return np.asarray(channels, dtype=float)
