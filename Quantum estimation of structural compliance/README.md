# Q4 cantilever compliance with QSVT · V1–V6

Six fixed implementations share one input file and one experiment runner. Select any combination of meshes, versions and methods. A request for V6 always uses the hybrid V5 gate architecture with the V6 polynomial. There is no schedule search, automatic version switch or automatic simulator substitution.

## First run

Extract the ZIP. Open a terminal in the directory containing `main.py`. Use Python 3.11 or 3.12. The basic setup runs entirely on the local CPU.

```bash
python -m pip install -r requirements.txt
python main.py
```

The default input is the historical 8 × 4 example with all six versions, NumPy replay and a spectral diagnostic. Results go to a newly numbered subdirectory of `results/`. The controls in `inputs.py` are independent of the mathematical code in `v1.py` through `v6.py`.

For the illustrated Jupyter example, install `requirements-notebook.txt` and open `Q4_Versions.ipynb`. Run all cells in order. The settings are in Section 1. The notebook contains an exact source snapshot and also works in an empty directory. Set SOURCE_FOLDER to "." when running alongside the extracted Python files to evaluate changes you made to those files. The notebook settings cell controls the experiment. Enable SAVE_RESULTS to keep tables, phase files and figures. Enable EXPORT_QASM to retain measured circuits.

## Choose an experiment

Change the following three lists in `inputs.py` for a V5–V6 shape comparison.

```python
MESHES = [(4, 16), (8, 8), (16, 4)]
VERSIONS = ["V5", "V6"]
METHODS = ["numpy", "spectral", "cpp"]
```

These choices produce 18 result rows and six designs. A single item in a list restricts that dimension to one choice. Every method receives the same polynomial and the same fixed circuit for its mesh and version. Methods do not rerun the design stage. The classical FEM solve is a common reference.

Command-line arguments override the corresponding settings for one run. The following examples are independent.

```bash
python main.py --nx 16 --ny 4 --version V6 --method numpy --qasm
python main.py --meshes 4x16 8x8 16x4 --versions V5 V6 --methods numpy spectral cpp
python main.py --meshes 3x5 8x4 --versions all --methods plan
python main.py --meshes 8x4 --versions V3 V4 V5 V6 --methods numpy spectral --shots 100000 --repeats 3 --audit-block --output study
python main.py --nx 4 --ny 4 --versions V2 V6 --methods statevector mps --eps 0.0002
python main.py --help
```

| Method | What the result measures |
|---|---|
| numpy | Full NumPy statevector replay of the primitive gates |
| cpp | Separate C++17 replay of the emitted OpenQASM 2 instructions. Requires g++ on PATH |
| spectral | Classical evaluation of the synthesized phase sequence on the full spectrum. It checks the target independently of the gates |
| statevector | Qiskit Aer local statevector execution |
| mps | Qiskit Aer matrix product state execution |
| plan | Reference FEM, design, angles and logical counts only. No QSVT probability or compliance is reported |

For the optional Aer methods, install `requirements-aer.txt`. No accounts or credentials are used. The C++ reader accepts only the flat OpenQASM 2 subset written by this package.

## Exactly one circuit per version

| File | Historical design retained | Mathematical or circuit change |
|---|---|---|
| v1.py | V1 | General local Givens basis, multi-controlled binary shifts and single-interval Chebyshev filter |
| v2.py | V2 | Analytic Q4 local modes and full Fourier shifts with the original filter |
| v3.py | V3C | Combined indexing and spectral improvements, vertical Fourier input and the historical low-pair filter rule |
| v4.py | V4P | Shared address parities and parallel projector phases |
| v5.py | V5 | Binary carry on the low bit, Fourier shift on the high word and parallel projectors |
| v6.py | V5 circuit plus the multi-order V6 design | Uses only the V6 spectral policy and calls the fixed hybrid constructor in v5.py |

V1 preserves the archived square-element basis to avoid arbitrary changes in repeated eigenspaces. V1 and V2 originally exported circuits for fixed 8 × 4 registers. This package generalizes the register widths, load address and valid ranges for other grids. Their plain range tests differ from the offset indexing of V3–V6. The 8 × 4 results reproduce the historical primitive counts and depths.

Within V3–V5, the original rule uses the two lowest eigenvalues. It retains the single-interval filter when the gap is too small or the two-order polynomial offers no degree reduction. All three versions use the same unscaled model and filter rule. Each keeps its own circuit. V6 never calls this rule.

| Slenderness S = Nx / Ny | V6 eigenvalues requested | Explicitly fitted low modes |
|---|---:|---:|
| S ≤ 0.5 | 3 | 2 |
| 0.5 < S < 3 | 5 | 4 |
| S ≥ 3 | 8 | 7 |

The remaining eigenvalue sets the interval margin. V6 minimizes the sum of the absolute residual coefficients at each trial order. It keeps the V5 coefficient budget for the odd reciprocal polynomial and performs no extra peak rescaling. The new search is bounded only by MAX_DEGREE. Even if V6 requires more gates than V5, the V6 results are kept. For instance, 1 × 20 gives degrees 47 and 51 for V5 and V6. On 1 × 1, the requested five eigenvalues exceed the four free components. On 32 × 2, the interval margin overlaps a fitted mode. Both V6 cases are reported as infeasible.

## Model and inputs

The model is a solid rectangular cantilever in linear plane stress. Unit-square Q4 elements use 2 × 2 Gauss integration. The left edge is clamped. The single load acts vertically downward at the lower-right node. Each mesh size changes the physical rectangle. The model does not perform topology updates. The default unit force is a normalized benchmark.

| Setting in inputs.py | Meaning |
|---|---|
| YOUNG, POISSON, THICKNESS, LOAD | Positive Young’s modulus, Poisson ratio between −1 and 0.5, positive thickness and positive downward load magnitude |
| EPS | Residual tolerance as a fraction. Default 0.0002 |
| REPEATS | Repetitions of each selected evaluation after common setup |
| SHOTS, SEED | Optional sampling count and base seed. Zero shots omits sampling |
| AUDIT_BLOCK | Check the reconstructed stiffness factor, padding and inverse. Cases above 13 qubits record a skipped dense audit |
| MAX_DEGREE | Maximum odd polynomial degree, default 8191 |
| MAX_QUBITS, MAX_GATES | Gate simulation limits. Defaults are 19 and 2,000,000. The gate limit also applies to permanent circuit exports |
| EXPORT_QASM, OUTPUT | Keep measured OpenQASM 2 files and choose the parent of new run folders |

The spectral method is limited to 1,024 free components. The C++ reader has a hard maximum of 24 qubits. Statevector memory grows exponentially. The plan method avoids statevector replay but still computes a classical reference and all logical resources.

## Interpreting the outputs

- `settings.json` records numerical inputs, dependency versions and SHA-256 hashes of the solver files.
- `results.csv` contains one row per requested combination. `results.json` adds resource details, chosen eigenvalues, readout labels, high-precision V6 residual weights and raw trials.
- `trials.csv` is produced when there are successful evaluations. It contains individual timings and any requested finite-shot measurements. The child seed is stable under reordering of the lists.
- `paper_table.tex` contains one or more tables for each mesh. Include `\usepackage{graphicx}` in the preamble and `\input{paper_table.tex}` in the document.
- The folder for each successful design contains `case.json`, `phases.csv` and `polynomial.csv`. The phase file is indexed from zero in radians. The polynomial file gives the scaled odd Chebyshev coefficients. Use the readout wire order and all accepted marginal labels in case.json when replaying `circuit.qasm`.
- The notebook also saves PNG and SVG figures when exporting results with figures enabled.

Use rows whose status is `ok` for numerical comparisons. Infeasible designs, resource limits, missing methods, other errors or mismatched probabilities are explicitly marked. The remaining combinations continue. The command returns a nonzero exit code if any combination failed. An invalid shared configuration is rejected before execution.

Probability means the exact accepted marginal of the ideal simulator, or its spectral reconstruction. Compliance is C = FᵀK⁻¹F. Each circuit estimates C as p‖F‖²/(βγ²). Relative error is 100|C_Q/C − 1|. The default residual envelope implies an ideal compliance error of at most 0.040004% if achieved on all modes. The interval and low-mode checks are numerical. The classical diagnostic does not enter the circuit.

When SHOTS is positive, Aer samples a measured circuit. The other evaluation methods take independent ideal binomial draws. Wilson intervals in compliance units cover only sampling uncertainty. The main table reports medians across successful repeats. For multiple repeats, use trials.csv for individual successes, intervals and child seeds. The projected shot count uses a normal approximation for a 1% relative half-width with nominal 95% coverage. Total projected CX is this shot count times CX per circuit.

The gate set is H, X, CX, Ry and Rz. Depth uses layers on shared wires. CX depth uses the CX subsequence. Preparation and final corrections are included. Physical routing, measurement and rotation synthesis are excluded. These local measurements do not establish a hardware speedup.

Timing fields use seconds. Assembly and FEM time are shared once per mesh. Setup, response checks and gate counting are shared once per mesh and version. Method setup can include native circuit construction or the first C++ compilation. Execution and sampling have separate timings. Do not sum duplicated shared fields across methods. No schedule-selection step is performed.

## Python API

Run the following from the parent directory of the extracted Q4_Versions folder.

```python
import Q4_Versions as q4

batch = q4.run(meshes=[(8, 4), (16, 4)], versions=["V5", "V6"],
               methods=["numpy", "spectral"], output="study")
for row in batch.rows:
    print(row["mesh"], row["version"], row["method"], row["status"], row.get("compliance"))

program = q4.build("V6", 16, 4)
print(program.resources())
# With Qiskit installed, obtain the native unmeasured circuit.
# circuit = q4.build_circuit(program)
# q4.write_qasm(program, "example.qasm")
```

The shared mechanics, gates and phase synthesis are in `q4_core.py`. Common structured subroutines are in `structured.py`. Execution methods and the matrix audit are in `methods.py`. The batch logic lives in `experiment.py`. The separate `main.py` entry point reads `inputs.py`.

## Repeat the verification

From the folder containing main.py, run

```bash
python -m unittest -v
python main.py --meshes 8x4 4x16 8x8 16x4 3x5 4x8 6x2 1x20 --versions all --methods numpy spectral cpp --shots 100000 --output reproduced
```

The `verified/` directory contains the second full comparison, tests, phase files and audit summary. Across 144 combinations the largest absolute difference in success probability was 7.01 × 10⁻¹⁴ or less. The maximum ideal compliance error was 0.01739%. Fourteen automated tests passed. One optional Aer integration test was skipped because Qiskit Aer was unavailable. These results use local NumPy and C++ replay plus full spectral diagnostics. Example timings are machine-dependent and should be repeated under controlled conditions for publication.
