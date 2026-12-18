"""Spherical-head acoustic diffraction and head-shadow simulation for wearables.

Smart glasses and earbuds sit on opposite sides of the human head. Unlike
free-field tabletop arrays, contralateral microphones experience both:
1. A creeping-wave propagation delay around the head (Woodworth-Schlosberg ITD).
2. Frequency-dependent head-shadow attenuation (Brown-Duda spherical diffraction
   filter: near-0 dB attenuation at low frequencies where lambda >> head diameter,
   increasing to ~10-20 dB at high frequencies on the shadowed side).

This module provides a deterministic, pure-NumPy analytical model for prototyping
wearable algorithms under realistic interaural level and time differences.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import ArrayGeometry, direction_vector

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def _incidence_angles_rad(
    geometry: ArrayGeometry,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
) -> FloatArray:
    """Angle in [0, pi] between source direction and each microphone's radial vector."""
    src_dir = direction_vector(azimuth_deg, elevation_deg)
    centered = geometry.centered_positions_m
    radii = np.linalg.norm(centered, axis=-1, keepdims=True)
    unit_pos = np.divide(centered, radii, out=np.zeros_like(centered), where=radii > 0)
    cos_theta = np.clip(unit_pos @ src_dir, -1.0, 1.0)
    return np.arccos(cos_theta)


def head_shadow_delays(
    geometry: ArrayGeometry,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    *,
    head_radius_m: float = 0.0875,
    sound_speed_m_s: float = 343.0,
) -> FloatArray:
    """Non-negative creeping-wave arrival delays using the Woodworth-Schlosberg model.

    Microphones on the illuminated hemisphere (theta <= pi/2) receive the direct
    projection; shadowed microphones (theta > pi/2) include the curved creeping
    path around a rigid sphere of radius ``head_radius_m``.
    """
    if head_radius_m <= 0 or sound_speed_m_s <= 0:
        raise ValueError("head_radius_m and sound_speed_m_s must be positive")
    theta = _incidence_angles_rad(geometry, azimuth_deg, elevation_deg)
    # Path relative to sphere center: -a*cos(theta) on lit side, a*(theta - pi/2) on shadowed side
    path_m = np.where(
        theta <= 0.5 * np.pi,
        -head_radius_m * np.cos(theta),
        head_radius_m * (theta - 0.5 * np.pi),
    )
    delays = path_m / sound_speed_m_s
    return delays - float(delays.min())


def head_shadow_transfer(
    frequencies_hz: ArrayLike,
    geometry: ArrayGeometry,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    *,
    head_radius_m: float = 0.0875,
    alpha_min: float = 0.1,
    theta_min_deg: float = 150.0,
    sound_speed_m_s: float = 343.0,
) -> ComplexArray:
    """Frequency-domain Brown-Duda spherical head-shadow transfer function [M, F].

    Combines the first-order shelving diffraction response (frequency-dependent
    ILD) with the Woodworth-Schlosberg creeping-wave phase delay.
    """
    freqs = np.asarray(frequencies_hz, dtype=float)
    if freqs.ndim != 1 or np.any(freqs < 0):
        raise ValueError("frequencies_hz must be a 1-D array of non-negative frequencies")
    if head_radius_m <= 0 or sound_speed_m_s <= 0:
        raise ValueError("head_radius_m and sound_speed_m_s must be positive")
    if not (0.0 < alpha_min <= 1.0):
        raise ValueError("alpha_min must lie in (0, 1]")
    if not (90.0 <= theta_min_deg <= 180.0):
        raise ValueError("theta_min_deg must lie in [90, 180]")

    theta = _incidence_angles_rad(geometry, azimuth_deg, elevation_deg)
    theta_min = np.deg2rad(theta_min_deg)
    theta_clamped = np.minimum(theta, theta_min)

    # Brown & Duda (1998): alpha(theta) transitions smoothly from 2.0 (ipsilateral)
    # to alpha_min (contralateral shadow), normalized so ipsilateral gain is 1.0.
    alpha = (1.0 + 0.5 * alpha_min) + (1.0 - 0.5 * alpha_min) * np.cos(
        theta_clamped * np.pi / theta_min
    )
    alpha_norm = alpha / 2.0  # unity high-frequency gain on fully illuminated side (theta=0)

    omega_0 = 2.0 * sound_speed_m_s / head_radius_m
    j_omega_ratio = 1j * (2.0 * np.pi * freqs[None, :] / omega_0)
    shelving = (1.0 + j_omega_ratio * alpha_norm[:, None]) / (1.0 + j_omega_ratio)

    delays = head_shadow_delays(
        geometry,
        azimuth_deg,
        elevation_deg,
        head_radius_m=head_radius_m,
        sound_speed_m_s=sound_speed_m_s,
    )
    phase = np.exp(-2j * np.pi * delays[:, None] * freqs[None, :])
    return np.asarray(shelving * phase, dtype=np.complex128)


def simulate_head_shadow_scene(
    source: ArrayLike,
    geometry: ArrayGeometry,
    sample_rate_hz: int,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    *,
    snr_db: float | None = None,
    head_radius_m: float = 0.0875,
    alpha_min: float = 0.1,
    sound_speed_m_s: float = 343.0,
    rng: np.random.Generator | None = None,
) -> FloatArray:
    """Simulate multichannel wearable capture with spherical head-shadow diffraction."""
    mono = np.asarray(source, dtype=float)
    if mono.ndim != 1 or mono.size == 0:
        raise ValueError("source must be a non-empty 1-D signal")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")

    n_samples = mono.size
    n_fft = 1 << int(np.ceil(np.log2(max(n_samples + 256, 512))))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
    spectrum = np.fft.rfft(mono, n=n_fft)
    transfer = head_shadow_transfer(
        freqs,
        geometry,
        azimuth_deg,
        elevation_deg,
        head_radius_m=head_radius_m,
        alpha_min=alpha_min,
        sound_speed_m_s=sound_speed_m_s,
    )
    channels = np.fft.irfft(transfer * spectrum[None, :], n=n_fft, axis=-1)[:, :n_samples]

    if snr_db is not None:
        generator = rng if rng is not None else np.random.default_rng()
        signal_power = float(np.mean(channels**2))
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = generator.normal(0.0, np.sqrt(max(noise_power, 1e-18)), size=channels.shape)
        channels = channels + noise
    return np.asarray(channels, dtype=float)
