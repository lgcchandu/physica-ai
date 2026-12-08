# PhysicaAI Experimental Results

This document records verified experimental findings
from the PhysicaAI scientific machine learning
research framework.

Only completed and validated experiments are reported.

## P01: RF Numerical Solver Validation

### Status

Completed and verified.

Experiment date: December 8, 2026

Git commit:
67f038d52d089cc9e1d5b65b843e4d672aa27a4d

### Research Objective

Validate the numerical accuracy and physical
consistency of the vectorized ABCD-based RF
circuit simulator against an independently
assembled scikit-rf circuit network reference.

### Experimental Configuration

- Circuit topologies: lowpass, highpass, bandpass
- Reference impedances: 25, 50, and 75 ohms
- Random seeds: 42, 43, 44, 45, 46
- Parameter sets per seed: 10
- Unique RLC parameter sets: 50
- Resistance range: 1 to 100 ohms
- Inductance range: 10 to 500 nH
- Capacitance range: 10 to 500 pF
- Frequency range: 1 MHz to 1 GHz
- Frequency points per comparison: 201
- Numerical precision: complex128
- Absolute comparison tolerance: 1e-9
- Relative comparison tolerance: 1e-8
- Physical validation tolerance: 1e-9

### Verified Experimental Results

| Metric | Result |
|---|---:|
| Matched solver comparisons | 450 |
| Completed comparisons | 450 |
| Passed comparisons | 450 |
| Failed comparisons | 0 |
| Frequency evaluations | 90,450 |
| Complex S-parameter comparisons | 361,800 |
| Maximum absolute error | 1.3324302499511046e-15 |
| Median maximum absolute error | 7.816041058999314e-16 |
| Maximum passivity excess | 8.881784197001252e-16 |
| Maximum reciprocity error | 2.2148146093217493e-16 |
| Passivity violations above tolerance | 0 |
| Reciprocity violations above tolerance | 0 |
| Port power violations above tolerance | 0 |

### Topology-Specific Results

| Topology | Comparisons | Maximum absolute error |
|---|---:|---:|
| Lowpass | 150 | 1.33243e-15 |
| Highpass | 150 | 1.22195e-15 |
| Bandpass | 150 | 1.16573e-15 |

### Regression Testing

- Total tests: 125
- Passed: 125
- Failed: 0
- Errors: 0
- Skipped: 0
- Execution time: 0.983 seconds

### Experimental Environment

- Python: 3.11.18
- NumPy: 1.26.4
- Scikit-rf: 1.6.2
- Operating system: Linux
- Architecture: x86_64

### Reproducibility

The experiment can be reproduced using the
PhysicaAI RF Solver Validation GitHub Actions
workflow in full mode.

Alternatively, execute:

    python -m experiments.validate_rf_solver \
        --output-dir results/rf_validation

Dataset design SHA-256:

29e5797b53174efd5d170052ed273c9002df2847dc0eb993ba36481913123eb8

### Artifact Verification

The full experimental archive was inspected for:

- Archive integrity
- Experimental configuration completeness
- Design fingerprint consistency
- Raw response dimensions
- Numerical precision
- Response index consistency
- Independent numerical error recalculation
- Passivity
- Reciprocity
- Port power consistency

All inspected validation criteria passed.

### Scientific Findings

The vectorized ABCD implementation demonstrated
numerical agreement with the scikit-rf circuit
network reference across all 450 tested
configurations.

The maximum absolute difference was approximately
1.33e-15, consistent with floating-point rounding
levels for the tested configurations.

No physical consistency violations exceeding
the predefined numerical tolerance were detected.

### Research Limitations

Both implementations represent ideal lumped
passive electrical circuits.

The experiment does not establish agreement
with physical laboratory measurements or
commercial electromagnetic field solvers.

The evaluated parameter sets are reused across
topologies and reference impedances. Therefore,
450 comparisons do not represent 450 independent
random RLC parameter sets.

No neural surrogate accuracy, inference speedup,
or industrial deployment performance is claimed.

### Conclusion

P01 establishes numerical consistency of the
initial RF reference solver within the tested
parameter ranges and modeling assumptions.

The solver is suitable for proceeding to
controlled synthetic dataset generation.

---

Additional verified experiments will be
documented as the research progresses.

Author: Lohit Chandu Golli
