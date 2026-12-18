"""Block-based streaming interfaces for wearable-friendly processing.

Wearable DSP runs on short fixed-size blocks (2 ms to 16 ms), not on whole
recordings. This module provides a stateful streaming counterpart to the
offline reference beamformer so that latency and block-boundary behaviour can
be prototyped honestly: the streaming output should match the offline output
except for the modelled algorithmic delay.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .geometry import ArrayGeometry, relative_arrival_delays

FloatArray = NDArray[np.float64]


class StreamingDelayAndSum:
    """Stateful block-wise delay-and-sum beamformer.

    The far-field alignment delays for the look direction are converted to a
    per-channel fractional-sample delay, implemented with a small per-channel
    history buffer so that block boundaries introduce no discontinuities. The
    total algorithmic latency is exactly :attr:`latency_samples` samples
    (an integer, so ``streaming[latency:]`` can be compared sample-by-sample
    with the offline reference), which for wearable apertures under 20 cm
    stays below 10 samples at 16 kHz.

    Example::

        streamer = StreamingDelayAndSum(geometry, 16_000, look_azimuth_deg=35.0)
        for block in stream_blocks(signals, block_size=256):
            enhanced_block = streamer.process_block(block)
    """

    def __init__(
        self,
        geometry: ArrayGeometry,
        sample_rate_hz: int,
        look_azimuth_deg: float,
        *,
        look_elevation_deg: float = 0.0,
    ) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.geometry = geometry
        self.sample_rate_hz = sample_rate_hz
        delays_s = relative_arrival_delays(geometry, look_azimuth_deg, look_elevation_deg)
        # Advancing every channel is impossible causally; instead every
        # channel is delayed by (latency - own_delay) so the summed output is
        # the offline-aligned signal at a constant integer latency.
        delay_samples = delays_s * sample_rate_hz
        self.latency_samples = int(np.ceil(float(delay_samples.max()))) + 1
        self._channel_delays = self.latency_samples - delay_samples
        self._history = np.zeros((geometry.microphone_count, self.latency_samples))

    def process_block(self, block: ArrayLike) -> FloatArray:
        """Process one block of shape ``(microphones, block_samples)``."""

        samples = np.asarray(block, dtype=float)
        if samples.ndim != 2 or samples.shape[0] != self.geometry.microphone_count:
            raise ValueError("block must have shape (microphones, block_samples)")
        block_size = samples.shape[1]
        extended = np.concatenate([self._history, samples], axis=1)
        positions = np.arange(block_size, dtype=float) + self.latency_samples
        aligned = np.empty((self.geometry.microphone_count, block_size))
        for channel_index in range(self.geometry.microphone_count):
            source_positions = positions - self._channel_delays[channel_index]
            aligned[channel_index] = np.interp(
                source_positions,
                np.arange(extended.shape[1], dtype=float),
                extended[channel_index],
            )
        self._history = extended[:, -self.latency_samples :]
        return aligned.mean(axis=0)

    def reset(self) -> None:
        """Clear the internal history, e.g. when the look direction changes."""

        self._history = np.zeros_like(self._history)


class StreamingMVDR:
    """Stateful block-wise frequency-domain MVDR beamformer (STFT + WOLA).

    Maintains an exponentially smoothed spatial covariance matrix per frequency
    bin and solves the distortionless MVDR weights online as blocks arrive:

        R_t(f) = alpha * R_{t-1}(f) + (1 - alpha) * x_t(f) x_t(f)^H
        w_t(f) = (R_t(f) + gamma * I)^{-1} d(f) / (d(f)^H (R_t(f) + gamma * I)^{-1} d(f))

    Uses 50%-overlap sqrt-Hann analysis/synthesis windows for exact COLA
    reconstruction and an internal FIFO so arbitrary callback block sizes produce
    identical outputs with fixed algorithmic latency ``n_fft`` samples.
    """

    def __init__(
        self,
        geometry: ArrayGeometry,
        sample_rate_hz: int,
        look_azimuth_deg: float,
        *,
        look_elevation_deg: float = 0.0,
        n_fft: int = 256,
        forgetting_factor: float = 0.96,
        diagonal_loading: float = 1e-2,
    ) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if n_fft < 32 or (n_fft & (n_fft - 1)) != 0:
            raise ValueError("n_fft must be a power of two >= 32")
        if not (0.0 < forgetting_factor < 1.0):
            raise ValueError("forgetting_factor must lie in (0, 1)")
        if diagonal_loading <= 0:
            raise ValueError("diagonal_loading must be positive")

        self.geometry = geometry
        self.sample_rate_hz = sample_rate_hz
        self.n_fft = n_fft
        self.hop_size = n_fft // 2
        self.latency_samples = n_fft
        self.forgetting_factor = forgetting_factor
        self.diagonal_loading = diagonal_loading

        # Periodic Hann window satisfies exact 50%-overlap COLA: sum(win^2) == 1
        n = np.arange(n_fft, dtype=float)
        hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)
        self._window = np.sqrt(hann)

        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz)
        delays = relative_arrival_delays(geometry, look_azimuth_deg, look_elevation_deg)
        self._steering = np.exp(-2j * np.pi * freqs[:, None] * delays[None, :])
        self._n_bins = freqs.size
        self._n_mics = geometry.microphone_count

        self.reset()

    def reset(self) -> None:
        """Reset FIFO buffers, overlap-add tail, and spatial covariance state."""
        eye = np.eye(self._n_mics, dtype=np.complex128)
        self._cov = np.broadcast_to(eye * 1e-3, (self._n_bins, self._n_mics, self._n_mics)).copy()
        self._frame_count = 0
        self._in_queue = np.zeros((self._n_mics, self.hop_size), dtype=float)
        self._prev_half = np.zeros((self._n_mics, self.hop_size), dtype=float)
        self._ola_tail = np.zeros(self.hop_size, dtype=float)
        self._out_queue = np.zeros(0, dtype=float)

    def _process_hop(self, hop: FloatArray, *, update_covariance: bool) -> FloatArray:
        frame = np.concatenate([self._prev_half, hop], axis=1)
        self._prev_half = hop.copy()

        windowed = frame * self._window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)  # [M, F]
        out_spec = np.empty(self._n_bins, dtype=np.complex128)

        alpha = self.forgetting_factor
        eye = np.eye(self._n_mics, dtype=np.complex128)
        for f in range(self._n_bins):
            x = spec[:, f]
            if update_covariance:
                outer = np.outer(x, x.conj())
                if self._frame_count == 0:
                    self._cov[f] = outer
                else:
                    self._cov[f] = alpha * self._cov[f] + (1.0 - alpha) * outer
            cov = self._cov[f]
            scale = max(float(np.trace(cov).real / self._n_mics), 1e-12)
            loaded = cov + (self.diagonal_loading * scale) * eye
            d = self._steering[f]
            inv_d = np.linalg.solve(loaded, d)
            weights = inv_d / (d.conj() @ inv_d + 1e-12)
            out_spec[f] = weights.conj() @ x

        if update_covariance:
            self._frame_count += 1

        time_frame = np.fft.irfft(out_spec, n=self.n_fft) * self._window
        out_hop = self._ola_tail + time_frame[: self.hop_size]
        self._ola_tail = time_frame[self.hop_size :].copy()
        return out_hop

    def process_block(self, block: ArrayLike, *, update_covariance: bool = True) -> FloatArray:
        """Process one multichannel block of shape ``(microphones, block_samples)``."""
        samples = np.asarray(block, dtype=float)
        if samples.ndim != 2 or samples.shape[0] != self._n_mics:
            raise ValueError("block must have shape (microphones, block_samples)")
        block_size = samples.shape[1]
        if block_size == 0:
            return np.zeros(0, dtype=float)

        self._in_queue = np.concatenate([self._in_queue, samples], axis=1)
        produced = []
        while self._in_queue.shape[1] >= self.hop_size:
            hop = self._in_queue[:, : self.hop_size]
            self._in_queue = self._in_queue[:, self.hop_size :]
            produced.append(self._process_hop(hop, update_covariance=update_covariance))
        if produced:
            self._out_queue = np.concatenate([self._out_queue, *produced])

        if self._out_queue.size < block_size:
            pad = np.zeros(block_size - self._out_queue.size, dtype=float)
            self._out_queue = np.concatenate([pad, self._out_queue])

        out = self._out_queue[:block_size].copy()
        self._out_queue = self._out_queue[block_size:]
        return out


def stream_blocks(
    signals: ArrayLike,
    block_size: int,
) -> Iterator[FloatArray]:
    """Yield fixed-size blocks from an offline multichannel recording.

    The final partial block is zero-padded to ``block_size`` so consumers can
    assume a constant block length, mirroring real-time audio callbacks.
    """

    array = np.asarray(signals, dtype=float)
    if array.ndim != 2:
        raise ValueError("signals must have shape (microphones, samples)")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    total = array.shape[1]
    for start in range(0, total, block_size):
        block = array[:, start : start + block_size]
        if block.shape[1] < block_size:
            block = np.pad(block, ((0, 0), (0, block_size - block.shape[1])))
        yield block
