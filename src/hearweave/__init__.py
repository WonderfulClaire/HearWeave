"""HearWeave: spatial-audio building blocks for smart wearable devices."""

from .beamforming import delay_and_sum, mvdr_beamform
from .binaural import binaural_coherence_enhance
from .geometry import ArrayGeometry, asymmetric_earbuds_6mic, glasses_4mic
from .head_shadow import head_shadow_delays, head_shadow_transfer, simulate_head_shadow_scene
from .localization import gcc_phat, scan_azimuth_energy, srp_phat
from .metrics import si_sdr_db, snr_db
from .recordings import MultichannelRecording, load_recording
from .rir import (
    RoomConfig,
    direct_to_reverberant_ratio_db,
    generate_ism_rir,
    simulate_reverberant_scene,
)
from .simulation import apply_microphone_mismatch, simulate_plane_wave
from .streaming import StreamingDelayAndSum, StreamingMVDR, stream_blocks

__all__ = [
    "ArrayGeometry",
    "MultichannelRecording",
    "RoomConfig",
    "StreamingDelayAndSum",
    "StreamingMVDR",
    "apply_microphone_mismatch",
    "asymmetric_earbuds_6mic",
    "binaural_coherence_enhance",
    "delay_and_sum",
    "direct_to_reverberant_ratio_db",
    "gcc_phat",
    "generate_ism_rir",
    "glasses_4mic",
    "head_shadow_delays",
    "head_shadow_transfer",
    "load_recording",
    "mvdr_beamform",
    "scan_azimuth_energy",
    "si_sdr_db",
    "simulate_head_shadow_scene",
    "simulate_plane_wave",
    "simulate_reverberant_scene",
    "snr_db",
    "srp_phat",
    "stream_blocks",
]

__version__ = "0.4.0"
