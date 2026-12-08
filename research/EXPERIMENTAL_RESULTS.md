# PhysicaAI — Experimental Results

## Scientific Machine Learning for Physical Systems

**Author:** Lohit Chandu Golli

**Project:** PhysicaAI

**Research type:** Independent computational research

**Repository:** https://github.com/lgcchandu/physica-ai

**Last updated:** December 8, 2026

---

## 1. Research Overview

PhysicaAI is an independent scientific machine learning
research framework investigating surrogate modeling,
physical consistency, numerical simulation, data efficiency,
transfer learning, uncertainty quantification, and computational
performance across physical systems.

The initial research domain focuses on radio-frequency (RF)
circuits and complex scattering parameter responses.

All experimental results are documented with their
configurations, numerical validation criteria, reproducibility
information, and research limitations.

Numerical simulations, measured computational performance,
and machine learning prediction results are distinguished
throughout the research.

## 2. Experiment Registry

| Experiment | Description | Status |
|---|---|---|
| P01 | RF circuit solver validation | Completed |
| RF-DATASET-V1 | Reproducible RF dataset generation | Completed |
| RF-PREPROCESSING-V1 | Feature engineering and ML preprocessing | Completed |
| P02 | Sampling comparison and numerical sensitivity | Planned |
| P03 | Neural surrogate architecture comparison | Planned |
| P04 | Complex response representation comparison | Planned |
| P05 | Training data efficiency | Planned |
| P06 | Out-of-distribution generalization | Planned |
| P07 | Transfer learning and LoRA adaptation | Planned |
| P08 | Neural operator evaluation | Planned |
| P09 | Physics-informed learning | Planned |
| P10 | Graph neural network evaluation | Planned |
| P11 | Uncertainty quantification | Planned |
| P12 | Sensitivity and dimensionality reduction | Planned |
| P13 | Physical consistency and inverse design | Planned |
| P14 | Python and C++ numerical parity | Planned |
| P15 | Native inference performance | Planned |
| P16 | Cross-domain framework evaluation | Planned |

---

## P01 — RF Circuit Solver Validation

### Experimental Status

Completed and artifact-verified.

Experiment date: December 8, 2026

Measurement type: Numerical simulation

Git commit:

`67f038d52d089cc9e1d5b65b843e4d672aa27a4d`

### Research Objective

Validate the numerical correctness and physical consistency
of the PhysicaAI RF circuit simulator before generating
datasets for scientific machine learning.

The implemented simulator uses cascaded ABCD matrices
and converts the resulting network representation into
complex scattering parameters.

The numerical responses are compared against a separate
scikit-rf circuit-network solution path.

### Experimental Configuration

| Parameter | Configuration |
|---|---|
| Physical parameter sets | 50 |
| Random seeds | 42, 43, 44, 45, 46 |
| Designs per seed | 10 |
| Circuit topologies | Low-pass, high-pass, band-pass |
| Reference impedances | 25, 50, 75 ohms |
| Resistance range | 1–100 ohms |
| Inductance range | 10–500 nH |
| Capacitance range | 10–500 pF |
| Frequency range | 1 MHz–1 GHz |
| Frequency points | 201 |
| Frequency spacing | Logarithmic |
| Response precision | Complex128 |
| Absolute comparison tolerance | 1e-9 |
| Relative comparison tolerance | 1e-8 |
| Physical consistency tolerance | 1e-9 |

The same physical parameter sets were evaluated across
all circuit topologies and reference impedances.

### Experimental Scale

| Metric | Result |
|---|---:|
| Unique physical parameter sets | 50 |
| Circuit topologies | 3 |
| Reference impedances | 3 |
| Solver comparisons | 450 |
| Frequency evaluations | 90450 |
| Complex S-parameter comparisons | 361800 |
| Successful solver comparisons | 450 |
| Failed solver comparisons | 0 |

### Numerical Validation Results

| Metric | Result |
|---|---:|
| Maximum absolute comparison error | 1.3324302499511046e-15 |
| Median per-case maximum error | 7.816041058999314e-16 |
| Maximum singular value | 1.0000000000000009 |
| Maximum passivity excess | 8.881784197001252e-16 |
| Maximum reciprocity error | 2.2148146093217493e-16 |
| Maximum outgoing port power | 0.9999999978837637 |
| Passivity violations | 0 |
| Reciprocity violations | 0 |
| Port power violations | 0 |

All 450 solver comparisons satisfied the configured
numerical comparison tolerances.

### Topology-Specific Results

| Topology | Comparisons | Maximum absolute error |
|---|---:|---:|
| Low-pass | 150 | 1.3324302499511046e-15 |
| High-pass | 150 | 1.2219547806213713e-15 |
| Band-pass | 150 | 1.1657341758564144e-15 |

### Physical Consistency

The following physical properties were evaluated:

- Passivity using the maximum singular value of the
  scattering matrix.
- Reciprocity using the difference between S12 and S21.
- Port power consistency using outgoing power for
  each incident port.
- Finite complex-valued numerical responses.

No physical consistency violations were detected
within the predefined tolerance.

### Regression Testing

| Metric | Result |
|---|---:|
| Total regression tests | 125 |
| Passed | 125 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 0 |
| Execution time | 0.983 seconds |

### Experimental Environment

- Python 3.11.18
- NumPy 1.26.4
- scikit-rf 1.6.2
- Linux x86_64
- CPU execution

### Artifact Integrity

Canonical physical design SHA-256:

`29e5797b53174efd5d170052ed273c9002df2847dc0eb993ba36481913123eb8`

The saved candidate and reference response arrays
were independently inspected.

The artifact audit verified:

- Archive integrity.
- Response array dimensions.
- Complex128 numerical precision.
- Finite numerical values.
- Expected experimental configuration coverage.
- Unique response indices.
- Numerical agreement between candidate and reference responses.
- Physical consistency metrics.
- Canonical design fingerprint.

### Reproduction

Run the full solver validation experiment:

```bash
python -m experiments.validate_rf_solver \
    --output-dir results/rf_validation
```

The experiment can also be executed through the
PhysicaAI RF Solver Validation GitHub Actions workflow.

### Research Limitations

- The simulator represents ideal lumped-element circuits.
- The experiment does not contain laboratory RF measurements.
- Full-wave electromagnetic simulation is outside the
  scope of this experiment.
- The reference solver uses a separate numerical solution
  path but shares the circuit topology construction.
- The original source code and regression tests were not
  independently re-executed during the external artifact audit.
- Numerical agreement does not establish the accuracy
  of a future machine learning surrogate.
- No inference acceleration or hardware performance
  improvement is claimed.

### Conclusion

P01 establishes numerical agreement between the implemented
ABCD-based RF circuit solver and the scikit-rf reference
solution across 450 controlled experimental configurations.

The validated simulator provides the numerical foundation
for subsequent RF dataset generation and scientific machine
learning experiments.

---

## RF-DATASET-V1 — Reproducible RF Dataset Generation

### Status

Completed and artifact-verified.

Experiment date: December 8, 2026

Git commit:

`17be14e73840aa2d47a5732260837526641ed3b1`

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

| Metric | Result |
|---|---:|
| Total tests | 231 |
| Passed | 231 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 0 |
| Execution time | 1.757 seconds |

### Dataset SHA-256 Fingerprints

In-distribution:

`2a562111f595a156bd662c17c61e54af34017e3887f56243e6df3c12a01e656e`

OOD resistance:

`fb494de0658fe7d8d97c52e0a25357568f28a4b65ba0a84c9fc32a5fb276f1aa`

OOD inductance:

`67026c352802be6286564cc6a5ed2539c493d63b319f2793c3136587c4219ab8`

OOD capacitance:

`e833774e57179c951abb0b56b134fae105ef29d20d8fdb39f9d71465685957c2`

OOD joint:

`53b1d80782e1db7d574902749dc57a67f11668cdf640d84affb6c426360a98bc`

### Deterministic Regeneration

The recorded regeneration experiment used 16
parameter sets and 21 frequency points.

Both regeneration runs produced the same SHA-256
fingerprint:

`1f7ae8d0809a43767855c3f4fa97a89110019ae623c5a5016b0ae395be77ad7a`

### Frozen Benchmark Release

The original verified full dataset was subsequently
published as a versioned GitHub release asset.

Release tag:

`rf-dataset-v1.0.0`

Release page:

https://github.com/lgcchandu/physica-ai/releases/tag/rf-dataset-v1.0.0

Archive filename:

`physica-ai-rf-dataset-full.zip`

Archive SHA-256:

`6610beeec36ba2bcdfa3d9bbd108b6600130e6c1d8a4eb4470a4467d355162b1`

Original dataset-generation commit:

`17be14e73840aa2d47a5732260837526641ed3b1`

Release tag commit:

`f8f801964b2ae33ee5cf666886a8e261ef67f6e6`

The release tag targets a newer source revision than
the original dataset-generation commit.

The original numerical arrays are preserved to ensure
consistent benchmark identity across subsequent experiments.

### Reproduction Commands

Generate the full datasets:

```bash
python -m experiments.generate_rf_datasets \
    --output-dir results/rf_datasets
```

Verify saved artifacts:

```bash
python -m experiments.verify_rf_datasets \
    --input-dir results/rf_datasets
```

The experiment can also be reproduced through
the PhysicaAI RF Dataset Generation GitHub Actions
workflow using full mode.

For downstream benchmark experiments, use the frozen
release rather than assuming that newly regenerated
arrays will be bitwise identical across execution environments.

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

- Cross-platform bitwise reproducibility of
  regenerated numerical arrays has not been established.

- No neural surrogate accuracy or inference
  acceleration is claimed at this stage.

### Conclusion

RF-DATASET-V1 establishes a physically consistent
synthetic dataset foundation for controlled scientific
machine learning research.

Real-imaginary float32 encoding is selected as the
initial neural network target representation,
while complex128 responses remain the reference
for numerical and physical evaluation.

The frozen dataset provides a consistent benchmark
for exploratory analysis, training-only preprocessing,
and subsequent surrogate modeling experiments.

---

## RF-PREPROCESSING-V1 — RF Feature Engineering and ML Preprocessing Validation

### Experimental Status

Completed: December 8, 2026

Status: Passed

Measurement type: Numerical simulation and computational
preprocessing

### Objective

Establish a reproducible, leakage-controlled preprocessing
pipeline for scientific machine learning models trained
on complex RF scattering parameters.

The experiment evaluates feature transformations,
training-only normalization, topology encoding,
target representation, deterministic batch coverage,
serialization, and benchmark integrity.

### Frozen Benchmark Dataset

The experiment consumes the original RF-DATASET-V1
benchmark distributed through GitHub Releases.

Release:

`rf-dataset-v1.0.0`

Archive:

`physica-ai-rf-dataset-full.zip`

Archive SHA-256:

`6610beeec36ba2bcdfa3d9bbd108b6600130e6c1d8a4eb4470a4467d355162b1`

Original dataset-generation commit:

`17be14e73840aa2d47a5732260837526641ed3b1`

Preprocessing experiment commit:

`92a0e88adf6eabb6363d6595221b7b69ef7e01af`

### Experimental Configuration

| Parameter | Value |
|---|---|
| Total physical designs | 6144 |
| Total circuit responses | 18432 |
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

### Feature Engineering

Three input representations were evaluated.

#### Raw Representation

The raw representation contains:

- Resistance.
- Inductance.
- Capacitance.
- Three one-hot topology indicators.

Total input dimensions: 6

#### Logarithmic Representation

The logarithmic representation contains:

- Base-10 logarithm of resistance.
- Base-10 logarithm of inductance.
- Base-10 logarithm of capacitance.
- Three one-hot topology indicators.

Total input dimensions: 6

#### Physics-Derived Representation

The physics-derived representation contains:

- Logarithmic resistance.
- Logarithmic inductance.
- Logarithmic capacitance.
- Characteristic LC frequency.
- Characteristic LC impedance.
- Series quality factor.
- Three one-hot topology indicators.

Total input dimensions: 9

The characteristic physical quantities are derived
from the following relationships:

$$
f_{LC} = \frac{1}{2\pi\sqrt{LC}}
$$

$$
Z_{LC} = \sqrt{\frac{L}{C}}
$$

$$
Q_{\mathrm{series}} = \frac{1}{R}\sqrt{\frac{L}{C}}
$$

These quantities are calculated exclusively from
physical circuit parameters without using target responses.

They represent characteristic circuit quantities and
should not be interpreted as the exact loaded resonance
frequency or quality factor of every circuit topology.

### Dataset Partitioning

| Partition | Physical designs | Circuit responses |
|---|---:|---:|
| Training | 2868 | 8604 |
| Validation | 614 | 1842 |
| In-distribution test | 614 | 1842 |
| OOD resistance | 512 | 1536 |
| OOD inductance | 512 | 1536 |
| OOD capacitance | 512 | 1536 |
| OOD joint | 512 | 1536 |
| Total | 6144 | 18432 |

Normalization statistics were fitted exclusively
on the training partition.

The recorded partition validation confirmed zero overlap
among the in-distribution training, validation, and test
partitions.

Out-of-distribution datasets remain evaluation-only.

### Normalization Results

| Representation | Input dimensions | Maximum normalized mean error | Maximum normalized standard deviation error |
|---|---:|---:|---:|
| Raw | 6 | 2.853249946863543e-15 | 5.551115123125783e-16 |
| Logarithmic | 6 | 3.661692056029397e-14 | 2.1094237467877974e-15 |
| Physics-derived | 9 | 4.7893019938871336e-14 | 2.4424906541753444e-15 |

All representations satisfied the predefined
normalization tolerance of 1e-10.

No constant physical features were detected.

All three recorded independent preprocessor
refits passed.

### Preprocessing Validation Results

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
| Sample checks | 55296 |
| Complex element checks | 44457984 |
| DataLoader batches across representations | 867 |
| Serialized preprocessor fingerprints matched | 3/3 |
| Recorded independent preprocessor refits passed | 3/3 |
| Research figure files generated | 10 |

The sample and complex element check counts include
repeated evaluation of the same benchmark data across
three feature representations.

They do not represent additional independent physical
simulations.

### DataLoader Coverage

| Partition | Responses | Batches per representation |
|---|---:|---:|
| Training | 8604 | 135 |
| Validation | 1842 | 29 |
| In-distribution test | 1842 | 29 |
| OOD resistance | 1536 | 24 |
| OOD inductance | 1536 | 24 |
| OOD capacitance | 1536 | 24 |
| OOD joint | 1536 | 24 |
| Total | 18432 | 289 |

Across the three feature representations, the
experiment recorded 867 DataLoader batches.

All 21 recorded partition audits passed.

The recorded checks confirmed complete sample coverage,
deterministic ordering, and zero duplicate samples.

The final incomplete training batch of 28 samples
was retained.

### Complex Target Representation

Each circuit response is represented by a tensor
with shape:

`(201, 8)`

The target channels use the following interleaved order:

| Channel index | Target |
|---|---|
| 0 | S11_real |
| 1 | S11_imag |
| 2 | S12_real |
| 3 | S12_imag |
| 4 | S21_real |
| 5 | S21_imag |
| 6 | S22_real |
| 7 | S22_imag |

Maximum absolute reconstruction error:

`4.2094204235882634e-08`

Acceptance tolerance:

`1e-07`

The observed reconstruction error was approximately
57.91% below the acceptance limit.

The Stage 5 grouped-to-Stage 6 interleaved channel
compatibility check passed.

This result measures numerical representation error
rather than machine learning prediction accuracy.

Training targets use float32, while the original
complex128 responses remain the evaluation reference.

### Training-Only Exploratory Data Analysis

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

The observed pairwise linear correlations are small.

These statistics do not establish statistical
independence or comparative sampling superiority.

### Serialized Preprocessor Fingerprints

Raw:

`3331738036abd42091e370d6cd323f9a19d4579fca6aa1a8327865df988a5800`

Logarithmic:

`4159cd6dba38c8a439c2a9981fa3396c2bb4e16b3b5108b840a497c01e718792`

Physics-derived:

`68fd476d7d3578818bd9bb9335350db8997343de568ddf9197787eb1a5861a6a`

All three serialized preprocessor fingerprints were
independently recalculated and matched the recorded
fingerprints.

The serialized configurations reference the original
frozen benchmark and the same training-index fingerprint.

### Research Figures

Five figure types were generated in PNG and PDF formats:

- Physical parameter distributions.
- Parameter-space coverage.
- Training parameter correlation matrix.
- Frequency-dependent transmission envelopes.
- Representative RF circuit responses.

| Figure | PNG resolution |
|---|---|
| Parameter distributions | 3560 × 1125 |
| Parameter-space coverage | 3560 × 1184 |
| Correlation matrix | 1458 × 1309 |
| Transmission envelopes | 3557 × 1181 |
| Representative RF responses | 3557 × 2063 |

All five PNG files passed image integrity checks.

All five PDF files contained valid PDF signatures.

Detailed visual and scientific review remains necessary
before incorporating the figures into a research paper.

### Reproducibility Investigation

An initial full preprocessing execution failed because
regenerated numerical datasets did not match the
registered Stage 5 SHA-256 fingerprints.

The original and regenerated experiments used identical
recorded dataset configurations and dependency versions
but different CPU models.

| Component | Original execution | Regenerated execution |
|---|---|---|
| CPU | AMD EPYC 9V74 | AMD EPYC 7763 |
| Python | 3.11.18 | 3.11.18 |
| NumPy | 1.26.4 | 1.26.4 |
| SciPy | 1.13.1 | 1.13.1 |
| scikit-rf | 1.6.2 | 1.6.2 |

The original and regenerated metadata files matched.

The numerical array archive hashes differed.

All five regenerated dataset fingerprints differed
from their registered benchmark fingerprints.

Hardware-dependent floating-point behavior was identified
as a plausible explanation.

The exact numerical cause was not conclusively established
because the failed preprocessing archive did not preserve
the regenerated response arrays.

Source-code differences were not conclusively excluded.

### Corrective Engineering

To ensure consistent downstream benchmark identity,
the original verified dataset was published as a
versioned GitHub release asset.

The revised preprocessing workflow performs the
following operations:

1. Retrieves the original frozen benchmark archive.
2. Verifies the complete archive SHA-256 checksum.
3. Extracts the original numerical datasets.
4. Verifies the individual dataset fingerprints.
5. Performs preprocessing using the verified benchmark.
6. Validates and serializes preprocessing configurations.
7. Generates experimental verification artifacts.

The subsequent full preprocessing experiment passed
without modifying the registered dataset fingerprints.

This correction preserves benchmark identity without
requiring cross-platform bitwise-identical regeneration.

### Experimental Environment

- Python 3.11.18
- NumPy 1.26.4
- SciPy 1.13.1
- PyTorch 2.6.0+cpu
- Matplotlib 3.9.2
- Linux x86_64
- CPU execution
- Single PyTorch computational thread

### Reproduction

Execute the `PhysicaAI RF Preprocessing` GitHub Actions
workflow with experiment mode set to `full`.

The workflow downloads and verifies the frozen benchmark,
executes regression tests, performs preprocessing, and
generates verification artifacts.

GitHub Actions:

https://github.com/lgcchandu/physica-ai/actions

The frozen benchmark is available at:

https://github.com/lgcchandu/physica-ai/releases/tag/rf-dataset-v1.0.0

### Research Limitations

- The benchmark contains ideal lumped-element numerical
  RF simulations rather than laboratory measurements
  or full-wave electromagnetic simulations.

- Preprocessing validation does not establish neural
  network prediction accuracy.

- The relative predictive performance of the three
  feature representations remains untested.

- Cross-platform bitwise reproducibility of dataset
  regeneration has not been established.

- The uploaded preprocessing archive contains verification
  reports and serialized configurations rather than
  the original numerical response arrays.

- Archive integrity, reported fingerprint consistency,
  serialized preprocessor hashes, and image integrity
  were independently checked.

- Numerical refitting and DataLoader traversal were
  not independently rerun during the external archive audit.

- Figure content requires detailed visual review
  before publication.

### Conclusion

RF-PREPROCESSING-V1 satisfied its recorded preprocessing
acceptance criteria across all three feature representations
and all seven dataset partitions.

The resulting pipeline establishes a reproducible
foundation for controlled scientific machine learning
experiments using a fixed RF benchmark, training-only
normalization, deterministic data partitioning, and
validated complex target representations.

Subsequent experiments will evaluate sampling strategies,
numerical sensitivity, predictive accuracy, generalization,
and computational efficiency.

---

## 3. Regression Testing Progress

| Development milestone | Regression tests passed |
|---|---:|
| Computational foundations | 50 |
| RF circuit solver | 125 |
| RF dataset generation | 231 |
| RF preprocessing | 361 |

The latest completed experimental workflow recorded
361 passing regression tests with zero failures,
zero errors, and zero skipped tests.

These values represent the regression suite size
at successive development milestones.

They must not be added together and presented
as a count of unique tests.

---

## 4. Current Research Status

### Completed Research Components

- Scientific research methodology.
- Physical domain abstraction.
- RF circuit fundamentals.
- ABCD matrix-based RF circuit simulation.
- Numerical reference-solver comparison.
- Physical consistency validation.
- Reproducible parameter sampling.
- Grouped dataset splitting.
- Out-of-distribution dataset generation.
- Complex response representation.
- Dataset serialization and fingerprinting.
- Frozen benchmark release.
- Training-only exploratory data analysis.
- Physical feature engineering.
- Training-only normalization.
- Topology encoding.
- PyTorch Dataset and DataLoader infrastructure.
- Preprocessor serialization.
- Data leakage prevention.
- Experimental artifact verification.

### Next Research Experiment

P02 — Controlled Sampling Comparison and Numerical
Sensitivity Analysis.

The planned experiment will compare:

- Uniform random sampling.
- Latin hypercube sampling.
- Scrambled Sobol sampling.

The experiment will use matched sampling budgets,
predefined random seeds, and common evaluation probes.

Additional investigations will examine frequency-grid
convergence and physical parameter sensitivity.

No comparative sampling conclusions are claimed
before experimental execution and verification.

---

## 5. Research Integrity Statement

PhysicaAI is an independent computational research
project.

All reported experimental measurements are distinguished
from planned experiments and research hypotheses.

Numerical simulation results are not represented as
laboratory measurements.

Representation reconstruction accuracy is not represented
as neural surrogate prediction accuracy.

Repeated evaluation of the same dataset is not represented
as additional independent physical simulations.

Research conclusions are limited to the experimental
configurations and evidence documented in this repository.

The project has not undergone peer review.

Future experimental results will be appended to this
document with their configurations, validation criteria,
source-code provenance, reproducibility information,
and limitations.

---

**Author:** Lohit Chandu Golli

**Project:** PhysicaAI

**Repository:** https://github.com/lgcchandu/physica-ai
