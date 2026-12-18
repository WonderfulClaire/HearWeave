<h1 align="center">HearWeave</h1>
<p align="center"><strong>Spatial audio, from geometry to reproducible experiments.</strong></p>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/TUTORIAL.md">Tutorial</a> ·
  <a href="docs/ALGORITHMS.md">Algorithms</a> ·
  <a href="docs/beambench.md">BeamBench</a>
</p>

![HearWeave: wearable geometry, spatial processing, reproducible experiments](docs/assets/project-overview.svg)

[![CI](https://github.com/WonderfulClaire/HearWeave/actions/workflows/ci.yml/badge.svg)](https://github.com/WonderfulClaire/HearWeave/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-00b7c7.svg)](LICENSE)

> Open spatial-audio building blocks for smart glasses and hearables. 面向智能穿戴设备的开箱即用多麦阵列工具包。

HearWeave is a lightweight Python toolkit for prototyping microphone-array processing on **AI glasses, earbuds, and other smart wearable devices**. It packages readable reference implementations, wearable geometry presets, deterministic synthetic data, and visualization helpers in one repository.

![HearWeave visual walkthrough](docs/assets/hearweave_showcase.gif)

The animation is a deterministic visual walkthrough of the checked-in synthetic scene—not a
runtime trace or real-device recording. It shows the declared microphone geometry, channel delays,
SRP-PHAT direction score, and the corresponding 2 kHz delay-and-sum beam.

![Smart-glasses geometry and beam pattern](docs/assets/array_and_beam_pattern.png)

## Why HearWeave

General speech-enhancement repositories usually assume linear or circular tabletop arrays. Wearable devices have different constraints: temple microphones, left/right cooperation, small asymmetric sub-arrays, head shadowing, and strict compute budgets. HearWeave starts from those device geometries while keeping every baseline easy to inspect.

## Included in v0.4

- Smart-glasses 4-microphone and asymmetric 6-microphone earbud presets
- Far-field multi-channel scene simulation with microphone-mismatch modelling
- **Spherical-head acoustic diffraction & head-shadow simulation** (`head_shadow_delays`, `head_shadow_transfer`, `simulate_head_shadow_scene`: Woodworth-Schlosberg creeping-wave ITD + Brown-Duda frequency-dependent ILD)
- **3-D Allen-Berkley Image-Source Method (ISM) room impulse response simulator** (`RoomConfig`, `generate_ism_rir`, `simulate_reverberant_scene`, `direct_to_reverberant_ratio_db`)
- Delay-and-sum and frequency-domain MVDR beamforming
- **Streaming block-based delay-and-sum AND online adaptive `StreamingMVDR`** (50%-overlap sqrt-Hann WOLA, exponential covariance smoothing, arbitrary callback block sizes)
- GCC-PHAT pairwise delay estimation
- Grid-based azimuth localization and band-limited, coherence-weighted SRP-PHAT
- Binaural coherence enhancement baseline
- SNR and SI-SDR metrics
- Geometry, beampattern, and localization visualizations
- Reproducible BeamBench benchmark comparing DAS vs MVDR under directional interference (`scripts/beambench.py`)
- Synthetic smart-glasses sample scene with no recorded speech
- Validated JSON + mono-WAV adapter for measured multichannel recordings
- A [step-by-step tutorial](docs/TUTORIAL.md) and a [full algorithm reference](docs/ALGORITHMS.md) with derivations and parameter guidance

## Quick start

```bash
git clone https://github.com/WonderfulClaire/HearWeave.git
cd HearWeave
python --version  # HearWeave requires Python 3.10+
python -m pip install --upgrade pip
python -m pip install .
hearweave-demo --output demo-output
```

This installs the same wheel-style package an end user receives. Contributors who want an
editable checkout can instead run `python -m pip install -e ".[dev]"` after upgrading pip.

```python
import numpy as np
from hearweave import delay_and_sum, glasses_4mic, srp_phat

scene = np.load("datasets/simulated_glasses_scene.npz")
geometry = glasses_4mic()
signals = scene["microphone_signals"]
sample_rate = int(scene["sample_rate_hz"])

azimuth, scores, grid = srp_phat(signals, geometry, sample_rate)
enhanced = delay_and_sum(signals, geometry, sample_rate, azimuth)
print(f"estimated direction: {azimuth:.1f}°")
```

New to microphone arrays? Start with the [tutorial](docs/TUTORIAL.md) — seven
copy-pasteable steps from geometry to a robustness experiment, all synthetic
and reproducible.

## Demo result

The checked-in scene is a deterministic smoke test: a synthetic speech-like probe reaches the glasses array from 35° with independent channel noise. It is not a benchmark or real-device accuracy claim.

![Localization scan](docs/assets/localization_scan.png)

Regenerate the dataset and figures with:

```bash
python -m pip install .
python scripts/generate_assets.py
python scripts/generate_showcase.py
```

## BeamBench benchmark

A reproducible synthetic benchmark compares **delay-and-sum** against **MVDR** on a smart-glasses scene with a target at 35°, an equal-power directional interferer at −60°, and isotropic channel noise at a swept input SNR.

- Full methodology, the results table, and the curve: [`docs/beambench.md`](docs/beambench.md).
- Reproducible figures (regenerated by the script):

  ![BeamBench curve](docs/assets/beambench_curve.png)

- Regenerate everything (table, curve, and the input/output waveform comparison) with:

  ```bash
  python scripts/beambench.py
  ```

  Results are seeded and fully deterministic.

### Installation troubleshooting

- `requires a different Python`: check `python --version`; macOS may still map `python3` to
  Python 3.9. Create the environment with Python 3.10 or newer.
- `editable mode currently requires a setuptools-based build`: the environment has an old pip.
  Use the end-user command `python -m pip install .`, or upgrade pip before an editable install.
- `hearweave-demo: command not found`: make sure the environment used for installation is active,
  or run `python -m hearweave.cli --output demo-output`.

## Design principles

1. **Wearable geometry first** — coordinates and device assumptions are explicit.
2. **Readable baselines** — reference code is suitable for learning and experiment scaffolding.
3. **Reproducible artifacts** — demos have fixed seeds and synthetic redistributable data.
4. **Honest boundaries** — simulations are never presented as real-device evidence.
5. **Composable APIs** — geometry, simulation, localization, enhancement, metrics, and plots stay separable.

Read [Algorithms and assumptions](docs/ALGORITHMS.md) before using results in a paper or product comparison — it now covers the mathematics, parameter cheat sheet, complexity, and failure modes of every shipped algorithm.

To connect measured hardware without guessing channel order or geometry, use the
[real-recording manifest and evaluation protocol](docs/REAL_RECORDINGS.md). The public repository
contains only a manifest template and synthetic tests—no private or third-party recordings.

## Scope and limitations

HearWeave is research and prototyping software—not a hearing aid, safety device, or clinically validated enhancement system. The simulator uses free-field propagation. The optional `apply_microphone_mismatch` helper adds per-channel gain and fixed timing errors; it does not model room acoustics, head-related transfer functions, or time-varying clock drift. These remain extension points.

## Roadmap

- [x] SRP-PHAT localization (v0.2, band-limited + coherence-weighted)
- [x] Microphone-mismatch simulation (v0.2)
- [x] Streaming/block-processing interfaces (v0.2, delay-and-sum)
- [x] BeamBench integration examples (v0.3, reproducible DAS vs MVDR on synthetic glasses scene with interferer)
- [x] PyPI package and Trusted Publishing (v0.3)
- [x] Measured and simulated wearable RIR loaders (v0.4, 3-D Allen-Berkley ISM simulator)
- [ ] Multi-source tracking
- [x] Head-shadow simulation (v0.4, Woodworth-Schlosberg ITD + Brown-Duda spherical diffraction ILD)
- [x] Streaming MVDR (v0.4, STFT/WOLA recursive covariance adaptive MVDR) and block-based localization
- [ ] ONNX-friendly low-compute baselines
- [x] Real-device recording manifest, validated WAV adapter, and evaluation protocol
- [ ] Measured dataset releases and device-specific calibration adapters

## Contributing

New device layouts, algorithms, tests, and reproducible evaluation fixtures are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Security or privacy issues should use the [private reporting flow](SECURITY.md).

If HearWeave supports published work, the repository includes a machine-readable
[citation file](CITATION.cff).

## Papers and technical reports

This section tracks publications, technical reports, and notes that build on
or cite HearWeave. Submit additions via a pull request that links the
artifact and adds a one-line description.

| Type | Title | Venue / year | Link |
|---|---|---|---|
| Technical report | BeamBench: a reproducible DAS vs MVDR benchmark on synthetic smart-glasses scenes | v0.3, 2026 | [`docs/beambench.md`](docs/beambench.md) |
| Documentation | Algorithms, parameter cheat sheet, complexity, and failure modes | v0.2, 2026 | [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md) |
| Documentation | Step-by-step end-to-end tutorial (7 stages) | v0.2, 2026 | [`docs/TUTORIAL.md`](docs/TUTORIAL.md) |
| Documentation | Real-device recording manifest and evaluation protocol | v0.3, 2026 | [`docs/REAL_RECORDINGS.md`](docs/REAL_RECORDINGS.md) |

_To add a paper or report: open a PR that appends a row with the venue, year,
and a stable link (DOI, arXiv ID, or repository path)._

## License

[MIT](LICENSE)
