"""Unit tests for spherical head-shadow, 3-D ISM RIR, and StreamingMVDR."""

from __future__ import annotations

import unittest

import numpy as np

from hearweave import (
    RoomConfig,
    StreamingDelayAndSum,
    StreamingMVDR,
    direct_to_reverberant_ratio_db,
    generate_ism_rir,
    glasses_4mic,
    head_shadow_delays,
    head_shadow_transfer,
    si_sdr_db,
    simulate_head_shadow_scene,
    simulate_plane_wave,
    simulate_reverberant_scene,
    stream_blocks,
)
from hearweave.simulation import speech_like_probe


class WearableAcousticsTests(unittest.TestCase):
    def test_head_shadow_symmetry_and_high_frequency_ild(self) -> None:
        geom = glasses_4mic()
        freqs = np.array([250.0, 1000.0, 4000.0])

        # Front incidence (azimuth=90 deg -> +y axis): left and right temples are symmetric
        h_front = head_shadow_transfer(freqs, geom, azimuth_deg=90.0)
        self.assertAlmostEqual(abs(h_front[0, 2]), abs(h_front[2, 2]), places=6)
        delays_front = head_shadow_delays(geom, azimuth_deg=90.0)
        self.assertAlmostEqual(delays_front[0], delays_front[2], places=6)

        # Right incidence (azimuth=0 deg -> +x axis): right mics (2,3) lit, left mics (0,1) shadowed
        h_right = head_shadow_transfer(freqs, geom, azimuth_deg=0.0)
        ild_low_db = 20.0 * np.log10(abs(h_right[2, 0]) / abs(h_right[0, 0]))
        ild_high_db = 20.0 * np.log10(abs(h_right[2, 2]) / abs(h_right[0, 2]))
        self.assertGreater(ild_high_db, ild_low_db + 3.0)
        self.assertGreater(ild_high_db, 5.0)

        # Simulated scene is deterministic and preserves channel shape
        probe = speech_like_probe(16_000, duration_s=0.4)
        s1 = simulate_head_shadow_scene(
            probe, geom, 16_000, azimuth_deg=0.0, snr_db=20.0, rng=np.random.default_rng(1)
        )
        s2 = simulate_head_shadow_scene(
            probe, geom, 16_000, azimuth_deg=0.0, snr_db=20.0, rng=np.random.default_rng(1)
        )
        self.assertEqual(s1.shape, (4, probe.size))
        np.testing.assert_allclose(s1, s2, atol=1e-12)
        # Right (ipsilateral) channel has higher energy, strongly pronounced at high frequency
        self.assertGreater(float(np.mean(s1[2] ** 2)), float(np.mean(s1[0] ** 2)))
        t = np.arange(1600) / 16_000.0
        tone_3khz = np.sin(2.0 * np.pi * 3000.0 * t)
        s_hi = simulate_head_shadow_scene(tone_3khz, geom, 16_000, azimuth_deg=0.0)
        self.assertGreater(float(np.mean(s_hi[2] ** 2)), float(np.mean(s_hi[0] ** 2)) * 2.5)

    def test_ism_rir_direct_arrival_and_rt60_drr_monotonicity(self) -> None:
        geom = glasses_4mic()
        fs = 16_000
        src = np.array([3.2, 2.8, 1.5])
        center = np.array([1.5, 2.0, 1.5])

        room_dry = RoomConfig((5.0, 4.0, 3.0), rt60_s=0.15)
        room_wet = RoomConfig((5.0, 4.0, 3.0), rt60_s=0.60)
        rir_dry = generate_ism_rir(geom, room_dry, src, center, fs, max_order=4)
        rir_wet = generate_ism_rir(geom, room_wet, src, center, fs, max_order=4)

        self.assertEqual(rir_dry.shape[0], geom.microphone_count)
        # Direct peak timing matches Euclidean distance / speed of sound within 1 sample
        mic0_pos = geom.centered_positions_m[0] + center
        expected_delay = np.linalg.norm(src - mic0_pos) * fs / room_dry.sound_speed_m_s
        measured_peak = int(np.argmax(np.abs(rir_dry[0])))
        self.assertLessEqual(abs(measured_peak - expected_delay), 1.5)

        drr_dry = direct_to_reverberant_ratio_db(rir_dry, fs)
        drr_wet = direct_to_reverberant_ratio_db(rir_wet, fs)
        self.assertGreater(drr_dry, drr_wet)

        probe = speech_like_probe(fs, duration_s=0.4)
        reverb_scene = simulate_reverberant_scene(
            probe, geom, room_dry, src, center, fs, snr_db=25.0, max_order=3,
            rng=np.random.default_rng(42),
        )
        self.assertEqual(reverb_scene.shape, (4, probe.size))

    def test_streaming_mvdr_block_invariance_and_interference_rejection(self) -> None:
        geom = glasses_4mic()
        fs = 16_000
        rng = np.random.default_rng(7)
        target = speech_like_probe(fs, duration_s=1.5)
        interferer = rng.normal(0.0, 1.0, size=target.size)
        interferer *= np.sqrt(np.mean(target**2) / np.mean(interferer**2))

        sig_target = simulate_plane_wave(target, geom, fs, azimuth_deg=35.0)
        sig_interf = simulate_plane_wave(interferer, geom, fs, azimuth_deg=-60.0)
        noise = rng.normal(0.0, 0.05 * np.std(target), size=sig_target.shape)
        mixture = sig_target + sig_interf + noise

        # Block-size invariance: 128 vs 256 samples yield identical output
        mvdr_128 = StreamingMVDR(geom, fs, look_azimuth_deg=35.0, n_fft=256)
        out_128 = np.concatenate(
            [mvdr_128.process_block(b) for b in stream_blocks(mixture, 128)]
        )[: mixture.shape[1]]

        mvdr_256 = StreamingMVDR(geom, fs, look_azimuth_deg=35.0, n_fft=256)
        out_256 = np.concatenate(
            [mvdr_256.process_block(b) for b in stream_blocks(mixture, 256)]
        )[: mixture.shape[1]]
        np.testing.assert_allclose(out_128, out_256, atol=1e-12)

        # Compare steady-state second half against StreamingDelayAndSum
        das = StreamingDelayAndSum(geom, fs, look_azimuth_deg=35.0)
        out_das = np.concatenate(
            [das.process_block(b) for b in stream_blocks(mixture, 256)]
        )[: mixture.shape[1]]

        half = target.size // 2
        lat_m = mvdr_256.latency_samples
        lat_d = das.latency_samples
        ref = target[half : -max(lat_m, lat_d)]
        sdr_mvdr = si_sdr_db(ref, out_256[half + lat_m : half + lat_m + ref.size])
        sdr_das = si_sdr_db(ref, out_das[half + lat_d : half + lat_d + ref.size])
        self.assertGreater(sdr_mvdr, sdr_das + 3.0)


if __name__ == "__main__":
    unittest.main()
