---

## RF-DATASET-V1: Reproducible RF Dataset Generation

### Status

Completed and artifact-verified.

Experiment date: December 8, 2026

Git commit:
17be14e73840aa2d47a5732260837526641ed3b1

### Research Objective

Establish a reproducible scientific machine learning
dataset pipeline for complex RF scattering responses,
including parameter sampling, grouped dataset splitting,
out-of-distribution evaluation, numerical representation,
physical consistency, and artifact fingerprinting.

### Experimental Configuration

- Measurement type: numerical simulation
- Sampling method: scrambled Sobol
- ID sampling seed: 42
- Split seed: 43
- ID parameter sets: 4096
- OOD scenarios: 4
- OOD parameter sets per scenario: 512
- OOD seeds: 101, 102, 103, 104
- Circuit topologies: lowpass, highpass, bandpass
- Reference impedance: 50 ohms
- Frequency range: 1 MHz to 1 GHz
- Frequency points: 201
- Frequency spacing: logarithmic
- Raw response precision: complex128
- Physical tolerance: 1e-9

### Dataset Composition

| Dataset | Designs | Circuit responses |
|---|---:|---:|
| Training | 2868 | 8604 |
| Validation | 614 | 1842 |
| ID testing | 614 | 1842 |
| OOD resistance | 512 | 1536 |
| OOD inductance | 512 | 1536 |
| OOD capacitance | 512 | 1536 |
| OOD joint | 512 | 1536 |
| Total | 6144 | 18432 |

All topology responses associated with a single
parameter set remain within the same dataset split.

### Verified Dataset Results

| Metric | Result |
|---|---:|
| Generated datasets | 5 |
| Unique physical parameter sets | 6144 |
| Circuit responses | 18432 |
| Frequency evaluations | 3704832 |
| Complex S-parameter values | 14819328 |
| Duplicate parameter sets | 0 |
| Split overlap | 0 |
| ID-OOD overlap | 0 |
| Nonfinite numerical values | 0 |
| OOD designs outside ID domain | 2048/2048 |
| Verified content fingerprints | 5/5 |
| Verified manifest file hashes | 10/10 |

### Numerical and Physical Validation

| Metric | Result |
|---|---:|
| Recorded reference comparisons | 120 |
| Recorded reference comparisons passed | 120 |
| Reported maximum reference error | 1.1144649932300827e-15 |
| Maximum singular value | 1.000000000000001 |
| Maximum passivity excess | 1.1102230246251565e-15 |
| Maximum reciprocity error | 2.3097242142629586e-16 |
| Maximum outgoing port power | 0.9999999998643143 |
| Passivity violations | 0 |
| Reciprocity violations | 0 |
| Port power violations | 0 |

Physical metrics were independently recalculated
from the saved complex-valued response arrays.

### Complex Representation Results

| Representation | Precision | Maximum absolute error |
|---|---|---:|
| Real-imaginary | float32 | 4.2094204235882634e-08 |
| Real-imaginary | float64 | 0 |
| Magnitude-phase | float32 | 1.2284669047053287e-07 |
| Magnitude-phase | float64 | 4.0412728104402656e-16 |

All representation checks satisfied their predefined
numerical acceptance thresholds.

Real-imaginary float32 encoding demonstrated
approximately 65.73% lower maximum reconstruction
error than magnitude-phase float32 encoding.

This result concerns numerical representation
accuracy, not neural surrogate prediction accuracy.

### Dataset Storage

| Metric | Result |
|---|---:|
| Raw response bytes | 237109248 |
| Compressed NPZ array bytes | 152360871 |
| Raw response storage | 226.125 MiB |
| Compressed array storage | 145.30 MiB |
| Storage reduction | 35.74% |

Compressed arrays include parameters, frequency
coordinates, responses, and applicable split indices.

### Sampling Statistics

- Sampling dimensions: 3
- ID sample count: 4096
- Duplicate samples: 0
- Recorded centered discrepancy:
  2.0516684329230372e-07

Comparative sampling performance will be evaluated
in subsequent controlled experiments.

### Regression Testing

- Total tests: 231
- Passed: 231
- Failed: 0
- Errors: 0
- Skipped: 0
- Execution time: 1.757 seconds

### Dataset SHA-256 Fingerprints

In-distribution:

2a562111f595a156bd662c17c61e54af34017e3887f56243e6df3c12a01e656e

OOD resistance:

fb494de0658fe7d8d97c52e0a25357568f28a4b65ba0a84c9fc32a5fb276f1aa

OOD inductance:

67026c352802be6286564cc6a5ed2539c493d63b319f2793c3136587c4219ab8

OOD capacitance:

e833774e57179c951abb0b56b134fae105ef29d20d8fdb39f9d71465685957c2

OOD joint:

53b1d80782e1db7d574902749dc57a67f11668cdf640d84affb6c426360a98bc

### Deterministic Regeneration

The recorded regeneration experiment used 16
parameter sets and 21 frequency points.

Both regeneration runs produced the same SHA-256
fingerprint:

1f7ae8d0809a43767855c3f4fa97a89110019ae623c5a5016b0ae395be77ad7a

### Reproduction Commands

Generate the full datasets:

    python -m experiments.generate_rf_datasets \
        --output-dir results/rf_datasets

Verify saved artifacts:

    python -m experiments.verify_rf_datasets \
        --input-dir results/rf_datasets

The experiment can also be reproduced through
the PhysicaAI RF Dataset Generation GitHub Actions
workflow using full mode.

### Research Limitations

- All data originates from ideal lumped passive
  circuit simulations rather than laboratory
  measurements or electromagnetic field solvers.

- The 18432 circuit responses correspond to 6144
  unique physical parameter sets evaluated across
  three topologies.

- Independent solver comparisons cover selected
  designs rather than every generated response.

- Deterministic regeneration was recorded for a
  smaller configuration, not the entire dataset.

- The artifact audit independently verified
  arrays, hashes, split isolation, OOD separation,
  physical consistency, and representation errors.

- The original source code, regression tests,
  scikit-rf comparisons, and regeneration runs
  were not independently re-executed during
  the external artifact audit.

- No neural surrogate accuracy or inference
  acceleration is claimed at this stage.

### Conclusion

RF-DATASET-V1 establishes a reproducible,
physically consistent synthetic dataset foundation
for controlled scientific machine learning research.

Real-imaginary float32 encoding is selected as the
initial neural network target representation,
while complex128 responses remain the reference
for numerical and physical evaluation.

The dataset is ready for exploratory analysis,
training-only preprocessing, and subsequent
surrogate modeling experiments.

Author: Lohit Chandu Golli
