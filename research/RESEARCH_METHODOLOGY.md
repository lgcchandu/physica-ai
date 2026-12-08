# PhysicaAI Research Methodology

## 1. Research Title

Scientific Machine Learning and Physics-Aware Neural
Surrogate Modeling for Computational Engineering Systems

## 2. Research Classification

- Independent computational research
- Scientific machine learning
- Applied artificial intelligence
- Computational engineering
- Neural surrogate modeling
- Efficient machine learning systems

## 3. Research Motivation

Physics-based numerical simulations are widely used
to analyze and design engineering systems.

Repeated numerical evaluations can become expensive
when exploring large parameter spaces, performing
optimization, or estimating uncertainty.

Machine learning surrogate models provide an
alternative approach by approximating relationships
between physical inputs and simulated responses.

However, predictive accuracy alone is insufficient
for establishing scientific reliability.

Surrogate models must also be evaluated for physical
consistency, generalization, uncertainty, computational
cost, and reproducibility.

PhysicaAI investigates these properties using
controlled computational experiments.

## 4. Research Domains

### Phase 1: RF Engineering

- Passive electrical circuits
- RLC networks
- Frequency-domain responses
- Complex-valued S-parameters
- Parameterized circuit configurations
- Inverse circuit design

### Phase 2: Thermal Systems

- One-dimensional heat conduction
- Diffusion processes
- Initial and boundary conditions
- Spatial and temporal temperature fields

### Phase 3: Fluid Dynamics

- One-dimensional Burgers' equation
- Nonlinear transport and diffusion
- Parameterized initial conditions
- Reduced computational benchmarks

### Future Extension: Mechanical Systems

- Mass-spring-damper systems
- Oscillation and vibration
- Parameterized dynamical responses

The initial experiments focus on RF engineering.
Additional domains will be introduced only after
the core research infrastructure is validated.

## 5. Research Questions

### RQ01: Surrogate Accuracy

Can neural surrogate models approximate reference
numerical simulations with useful predictive accuracy?

### RQ02: Architecture Comparison

How do classical regression, MLP, CNN, Transformer,
and neural operator architectures compare under
controlled experimental conditions?

### RQ03: Data Efficiency

How does predictive accuracy change as the amount
of available training data increases or decreases?

### RQ04: Model Adaptation

Can pretrained models adapt to new physical
conditions using fewer trainable parameters
or fewer target-domain training examples?

### RQ05: Physical Consistency

Can physics-informed objectives or constraints
reduce physically inconsistent predictions?

### RQ06: Generalization and Uncertainty

How do surrogate models behave under distribution
shift, and can predictive uncertainty identify
unreliable predictions?

### RQ07: Computational Efficiency

How do Python and native C++ inference implementations
compare in prediction accuracy, latency, throughput,
and memory consumption?

### RQ08: Framework Reusability

Can shared data, training, evaluation, and deployment
components support multiple physical domains without
substantial domain-specific redevelopment?

## 6. Research Hypotheses

These hypotheses are proposed research expectations.
They are not established experimental findings.

### H01: Nonlinear Surrogate Accuracy

Neural surrogate models are expected to achieve
lower prediction error than simple linear regression
on sufficiently nonlinear physical response tasks.

### H02: Structured Neural Architectures

Architectures that exploit meaningful spatial,
frequency, or functional structure may outperform
unstructured baselines on suitable datasets.

No architecture is assumed to be universally superior.

### H03: Training Data Efficiency

Increasing training data is expected to improve
generalization, although diminishing returns may
occur beyond a task-dependent dataset size.

### H04: Parameter-Efficient Adaptation

Low-rank adaptation may achieve predictive accuracy
comparable to full fine-tuning while updating fewer
model parameters.

Training time and memory improvements must be
measured separately and are not assumed.

### H05: Physical Constraints

Physics-aware training objectives may reduce
physical constraint violations compared with
unconstrained training.

Any associated accuracy trade-offs will be reported.

### H06: Distribution Shift

Prediction error is expected to increase when
evaluating models outside their training distribution.

### H07: Predictive Uncertainty

Calibrated uncertainty estimates may help identify
high-error predictions and unreliable extrapolation.

Uncertainty quality will be evaluated empirically.

### H08: Native Inference

A native C++ inference implementation is expected
to reproduce Python model predictions within
predefined numerical tolerances.

Performance improvements are not assumed and
must be established through benchmarking.

## 7. Reference Simulation Standards

Reference simulation implementations must document:

- Governing equations
- Physical assumptions
- Units and parameter ranges
- Numerical methods
- Boundary and initial conditions where applicable
- Floating-point precision
- Solver tolerances
- Known analytical solutions
- Numerical convergence where applicable

RF simulations will initially use mathematical
circuit-level models with a real positive reference
impedance of 50 ohms.

Reference implementations will be validated against
analytical solutions and independent numerical
implementations where practical.

Numerical reference data must not be described as
physical laboratory measurements.

## 8. Dataset Generation

Each generated dataset must include:

- Dataset identifier
- Domain identifier
- Simulation configuration
- Physical parameter ranges
- Sampling method
- Random seed
- Input representation
- Output representation
- Units
- Sample identifiers
- Dataset split assignments
- Dataset fingerprint

Candidate sampling methods include:

- Uniform random sampling
- Latin hypercube sampling
- Sobol sequences
- Structured parameter grids

Sampling methods will be compared using matched
sample budgets where appropriate.

## 9. Dataset Splitting

The initial in-distribution split is:

- Training: 70 percent
- Validation: 15 percent
- Test: 15 percent

Splitting must occur at the physical design,
simulation case, or trajectory level.

Frequency points from the same circuit design
must not be distributed across independent splits.

Preprocessing statistics must be estimated using
training data only.

Validation data will be used for model selection
and hyperparameter tuning.

Final test data will not be used for training,
hyperparameter tuning, or early stopping.

Out-of-distribution test datasets will be generated
separately using predefined distribution shifts.

## 10. Model Families

Candidate model families include:

- Linear regression
- Ridge regression
- Gaussian process regression
- Multilayer perceptrons
- Convolutional neural networks
- Transformers
- Deep operator networks
- Fourier neural operators
- Physics-informed neural networks
- Graph neural networks

Each model must be evaluated on tasks compatible
with its architectural assumptions.

Neural operators must be evaluated on meaningful
function-to-function learning tasks.

Graph neural networks must use meaningful graph
representations of physical systems.

Physics-informed neural networks must incorporate
explicit governing equations or residuals.

Model complexity alone will not be considered
evidence of research quality.

## 11. Experimental Controls

Controlled comparisons will document:

- Dataset version
- Training and test splits
- Random seeds
- Model architecture
- Trainable parameter count
- Optimizer
- Learning rate
- Batch size
- Training budget
- Hyperparameter search budget
- Early stopping criteria
- Hardware configuration
- Software dependencies

The primary random seeds are:

42, 43, 44, 45, 46

Pilot experiments may use fewer seeds to validate
the experimental pipeline.

Final comparisons should use multiple independent
training runs when computationally practical.

Comparisons must disclose differences in parameter
counts, computational budgets, and tuning effort.

## 12. Evaluation Metrics

### Prediction Accuracy

- Mean absolute error
- Root mean squared error
- Relative L2 error
- Complex-valued response error

Metric definitions and aggregation methods must
be documented for each physical domain.

### RF-Specific Evaluation

- Complex S-parameter prediction error
- Magnitude response error
- Phase response error
- Passivity violations
- Reciprocity violations for reciprocal systems

Phase error calculations must account for angular
wrapping and near-zero response magnitudes.

Passivity and reciprocity checks must use the
appropriate physical assumptions.

### Generalization

- In-distribution prediction error
- Out-of-distribution prediction error
- Error across physical parameter ranges
- Error across unseen operating conditions

### Uncertainty

- Prediction interval coverage
- Prediction interval width
- Calibration error
- Error-uncertainty association

### Adaptation

- Trainable parameter count
- Target-domain prediction error
- Target-domain training sample count
- Training duration
- Peak memory consumption where measurable

### Computational Performance

- Median inference latency
- P95 inference latency
- Inference throughput
- Model storage size
- Memory consumption

Latency measurements must distinguish model execution
from preprocessing, serialization, and other overhead.

## 13. Statistical Reporting

Final experimental reports should include:

- Number of independent runs
- Mean
- Median
- Standard deviation
- Minimum and maximum
- Relevant percentiles
- Paired comparisons where appropriate

Confidence intervals will be reported where the
experimental design and sample size support them.

Statistical significance will not be claimed
without an appropriate statistical analysis.

Repeated measurements within a single training run
must not be treated as independent training runs.

## 14. Model Adaptation Protocol

Candidate adaptation strategies include:

- Training from scratch
- Frozen feature extraction
- Partial fine-tuning
- Full fine-tuning
- Low-rank adaptation

Adaptation experiments must use matched target
datasets and clearly documented source models.

Target test data must remain isolated from model
adaptation and hyperparameter selection.

## 15. Native Inference Protocol

Native inference experiments will investigate:

- C++17
- LibTorch
- Model serialization
- Python and C++ prediction parity
- Batch-size sensitivity
- Inference latency
- Throughput
- Memory consumption

Performance comparisons must control:

- Model weights
- Input tensors
- Data types
- Hardware
- Thread counts
- Batch sizes
- Warmup procedures
- Measurement boundaries

Numerical parity tolerances will be defined before
evaluating final model exports.

## 16. Experimental Execution

Each major experiment will follow:

1. Define research question and hypothesis.
2. Define baseline and evaluation metrics.
3. Implement the experimental configuration.
4. Execute automated validation tests.
5. Execute a small pilot experiment.
6. Inspect pilot results and pipeline correctness.
7. Freeze the final experimental configuration.
8. Execute the full experimental matrix.
9. Verify raw experimental artifacts.
10. Summarize findings and limitations.

Any changes made after pilot experiments must
be documented before final evaluation.

## 17. Reproducibility Requirements

Experimental artifacts should record:

- Git commit hash
- Python version
- Dependency versions
- Operating system
- CPU and GPU information where applicable
- Random seeds
- Experimental configurations
- Dataset fingerprints
- Model configuration
- Raw metrics
- Summary metrics
- Execution status

Failed runs must be recorded rather than silently
excluded from experimental reporting.

## 18. Research Integrity

PhysicaAI follows these principles:

- No fabricated experimental results.
- No unsupported performance claims.
- No selective reporting of favorable outcomes.
- No test dataset leakage.
- No misrepresentation of simulated measurements.
- No claims of industrial validation without evidence.
- No claims of peer review without actual peer review.
- No unsupported claims of commercial affiliation.

Negative results and limitations are legitimate
research findings.

## 19. Research Limitations

Initial experiments will use controlled mathematical
models and publicly available software.

The initial scope does not include:

- Physical RF laboratory measurements
- Commercial electromagnetic simulation validation
- Industrial certification
- Production-scale digital twin deployment
- Large-scale distributed GPU training

Results must be interpreted within the assumptions
and computational conditions of each experiment.

## 20. Expected Research Deliverables

- Reproducible simulation implementations
- Scientific machine learning datasets
- Trained surrogate models
- Model adaptation experiments
- Uncertainty and physical validation
- Native C++ inference implementations
- Automated regression tests
- Verified experimental artifacts
- Research visualizations
- Independent technical research report

## 21. Document Status

Version: 1.0

Status: Proposed research methodology

Established before experimental execution.

No experimental findings are claimed in this document.

Author: Lohit Chandu Golli
