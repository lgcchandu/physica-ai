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

---

## RF-PREPROCESSING-V1 — RF Feature Engineering and ML Preprocessing Validation

### Experimental status

Completed: December 8, 2026

Status: Passed

Measurement type: Numerical simulation and computational preprocessing

### Objective

Establish a reproducible, leakage-controlled preprocessing pipeline for scientific machine learning models trained on complex RF scattering parameters.

The experiment evaluates feature transformations, training-only normalization, topology encoding, target representation, deterministic batch coverage, serialization and benchmark integrity.

### Frozen benchmark dataset

The experiment consumes the original RF-DATASET-V1 benchmark distributed through GitHub Releases.

Release: `rf-dataset-v1.0.0`

Archive: `physica-ai-rf-dataset-full.zip`

Archive SHA-256:

`6610beeec36ba2bcdfa3d9bbd108b6600130e6c1d8a4eb4470a4467d355162b1`

Original dataset-generation commit:

`17be14e73840aa2d47a5732260837526641ed3b1`

Preprocessing experiment commit:

`92a0e88adf6eabb6363d6595221b7b69ef7e01af`

### Experimental configuration

| Parameter | Value |
|---|---|
| Total physical designs | 6,144 |
| Total circuit responses | 18,432 |
| Circuit topologies | Low-pass, high-pass, band-pass |
| Frequency points | 201 |
| Frequency range | 1 MHz–1 GHz |
| Reference impedance | 50 ohms |
| Feature representations | Raw, logarithmic, physics-derived |
| Normalization | Training-only standardization |
| Normalization precision | Float64 |
| Model input precision | Float32 |
| Training target precision | Float32 |
| Reference response precision | Complex128 |
| Batch size | 64 |
| DataLoader workers | 0 |
| Drop last batch | False |
| Random seed | 42 |

### Feature engineering

Three input representations were evaluated:

1. Raw: resistance, inductance, capacitance and three one-hot topology indicators.
2. Logarithmic: base-10 logarithms of resistance, inductance and capacitance, together with topology indicators.
3. Physics-derived: logarithmic physical parameters, characteristic LC frequency, characteristic LC impedance, series quality factor and topology indicators.

The raw and logarithmic representations contain six input features. The physics-derived representation contains nine input features.

The additional characteristic quantities are calculated from physical circuit parameters without using target responses.

### Dataset partitioning

| Partition | Physical designs | Circuit responses |
|---|---:|---:|
| Training | 2,868 | 8,604 |
| Validation | 614 | 1,842 |
| In-distribution test | 614 | 1,842 |
| OOD resistance | 512 | 1,536 |
| OOD inductance | 512 | 1,536 |
| OOD capacitance | 512 | 1,536 |
| OOD joint | 512 | 1,536 |
| Total | 6,144 | 18,432 |

Normalization statistics were fitted exclusively on the training partition.

The recorded partition validation confirmed zero overlap among the in-distribution training, validation and test partitions.

### Normalization results

| Representation | Input dimensions | Maximum normalized mean error | Maximum normalized standard deviation error |
|---|---:|---:|---:|
| Raw | 6 | 2.853249946863543e-15 | 5.551115123125783e-16 |
| Logarithmic | 6 | 3.661692056029397e-14 | 2.1094237467877974e-15 |
| Physics-derived | 9 | 4.7893019938871336e-14 | 2.4424906541753444e-15 |

All representations satisfied the predefined normalization tolerance of 1e-10.

No constant physical features were detected.

All three recorded independent preprocessor refits passed.

### Preprocessing validation results

| Metric | Result |
|---|---:|
| Regression tests passed | 361/361 |
| Regression test failures | 0 |
| Regression test errors | 0 |
| Regression test skips | 0 |
| Regression test execution time | 5.725 seconds |
| Source dataset fingerprints verified | 5/5 |
| Feature representations validated | 3/3 |
| Partition audits passed | 21/21 |
| Sample checks | 55,296 |
| Complex element checks | 44,457,984 |
| DataLoader batches across representations | 867 |
| Serialized preprocessor fingerprints matched | 3/3 |
| Recorded independent preprocessor refits passed | 3/3 |
| Research figure files generated | 10 |

The sample and complex element check counts include repeated evaluation of the same benchmark data across three feature representations. They do not represent additional independent physical simulations.

### Complex target representation

Each circuit response is represented by a tensor with shape (201, 8).

Channel order:

- S11_real
- S11_imag
- S12_real
- S12_imag
- S21_real
- S21_imag
- S22_real
- S22_imag

Maximum absolute reconstruction error:

`4.2094204235882634e-08`

Acceptance tolerance:

`1e-07`

The observed reconstruction error was approximately 57.91% below the acceptance limit.

The Stage 5 grouped-to-Stage 6 interleaved channel compatibility check passed.

This result measures numerical representation error rather than machine learning prediction accuracy.

### Training-only exploratory data analysis

| Parameter | Mean | Population standard deviation |
|---|---:|---:|
| Resistance (ohms) | 50.664793 | 28.600527 |
| Inductance (nH) | 255.591530 | 141.098688 |
| Capacitance (pF) | 252.786131 | 141.545873 |

Pairwise Pearson correlation coefficients:

| Parameter pair | Correlation |
|---|---:|
| Resistance–Inductance | -0.0022604 |
| Resistance–Capacitance | -0.0055956 |
| Inductance–Capacitance | -0.0198742 |

The observed pairwise linear correlations are small. These statistics do not establish statistical independence or comparative sampling superiority.

### Serialized preprocessor fingerprints

Raw:

`3331738036abd42091e370d6cd323f9a19d4579fca6aa1a8327865df988a5800`

Logarithmic:

`4159cd6dba38c8a439c2a9981fa3396c2bb4e16b3b5108b840a497c01e718792`

Physics-derived:

`68fd476d7d3578818bd9bb9335350db8997343de568ddf9197787eb1a5861a6a`

### Research figures

Five figure types were generated in PNG and PDF formats:

- Physical parameter distributions
- Parameter-space coverage
- Training parameter correlation matrix
- Frequency-dependent transmission envelopes
- Representative RF circuit responses

All five PNG files passed image integrity checks. All five PDF files contained valid PDF signatures.

### Reproducibility investigation

An initial full preprocessing execution failed because regenerated numerical datasets did not match the registered Stage 5 SHA-256 fingerprints.

The original and regenerated experiments used identical recorded dataset configurations and dependency versions but different CPU models.

Hardware-dependent floating-point behavior was identified as a plausible explanation. The exact numerical cause was not conclusively established because the failed preprocessing archive did not preserve the regenerated response arrays.

To ensure consistent downstream benchmark identity, the original verified dataset was published as a versioned GitHub release asset.

The revised workflow retrieves the frozen archive, checks its SHA-256 checksum and verifies the individual dataset fingerprints before preprocessing.

The subsequent full preprocessing experiment passed without modifying the registered dataset fingerprints.

### Experimental environment

- Python 3.11.18
- NumPy 1.26.4
- SciPy 1.13.1
- PyTorch 2.6.0+cpu
- Matplotlib 3.9.2
- Linux x86_64
- CPU execution
- Single PyTorch computational thread

### Reproduction

Execute the `PhysicaAI RF Preprocessing` GitHub Actions workflow with experiment mode set to `full`.

The workflow downloads and verifies the frozen benchmark, executes regression tests, performs preprocessing and generates verification artifacts.

### Limitations

- The benchmark contains ideal lumped-element numerical RF simulations rather than laboratory measurements or full-wave electromagnetic simulations.
- Preprocessing validation does not establish neural network prediction accuracy.
- The relative predictive performance of the three feature representations remains untested.
- Cross-platform bitwise reproducibility of dataset regeneration has not been established.
- The uploaded preprocessing archive contains verification reports and serialized configurations rather than the original numerical response arrays.
- Archive integrity, reported fingerprint consistency, serialized preprocessor hashes and image integrity were independently checked. Numerical refitting and DataLoader traversal were not independently rerun during the external archive audit.
- Figure content requires detailed visual review before publication.

### Conclusion

RF-PREPROCESSING-V1 satisfied its recorded preprocessing acceptance criteria across all three feature representations and all seven dataset partitions.

The resulting pipeline establishes a reproducible foundation for controlled scientific machine learning experiments using a fixed RF benchmark, training-only normalization, deterministic data partitioning and validated complex target representations.

Subsequent experiments will evaluate sampling strategies, numerical sensitivity, predictive accuracy, generalization and computational efficiency.
