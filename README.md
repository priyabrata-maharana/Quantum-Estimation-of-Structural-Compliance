# Quantum estimation of structural compliance

[Read the paper](Reducing_the_Polynomial_Degree_in_Quantum_Singular_Value_Transformation_for_Structural_Compliance_Estimation.pdf) · [Open the notebook](Quantum%20estimation%20of%20structural%20compliance/Q4_Versions.ipynb) · [View benchmark results](Quantum%20estimation%20of%20structural%20compliance/verified/results.csv) · [Solver documentation](Quantum%20estimation%20of%20structural%20compliance/README.md)

The 16 × 4 cantilever in this study has 160 unknown displacement components. Under a unit downward force at the free corner, its compliance equals the downward displacement at that corner. We estimate this single response from the fraction of circuit measurements that satisfy a specified acceptance condition.

The code compares six circuits that use **quantum singular value transformation (QSVT)** to apply a polynomial to the singular values of a stiffness matrix factor. We use the regular mesh to reduce the gate count for each application of this factor. Fitting selected low stiffness eigenvalues can reduce the number of applications. A direct finite element solve provides the reference compliance.

## Run the two-element example

Use Python 3.11 or 3.12. Run these commands from the repository root. The example runs locally on a CPU.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r "Quantum estimation of structural compliance/requirements.txt"
python "Quantum estimation of structural compliance/main.py" --meshes 2x1 --versions V6 --methods numpy spectral --shots 0
~~~

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`.

This reproduces the worked example in Section 3.5. `numpy` simulates the individual gates. `spectral` checks the same polynomial response independently using the stiffness eigenvalues and load projections. With `--shots 0`, both methods use ideal probabilities.

| Quantity | Expected value |
| --- | ---: |
| Direct finite element compliance | 26.131937 |
| Ideal circuit compliance | 26.131933 |
| Acceptance probability | 15.521% |
| Polynomial degree | 59 |
| Qubits | 8 |

To work interactively, install the notebook dependencies and launch JupyterLab.

~~~bash
python -m pip install -r "Quantum estimation of structural compliance/requirements-notebook.txt"
python -m jupyter lab "Quantum estimation of structural compliance/Q4_Versions.ipynb"
~~~

The notebook starts with the 8 × 4 comparison and uses an embedded copy of the solver. To run edited Python files, set `SOURCE_FOLDER = "."` in the settings cell with the notebook open in `Quantum estimation of structural compliance/`.

## Compare the six versions

The table compares all six versions on the **8 × 4 mesh** at a residual tolerance of 0.0002. Depth counts sequential layers of gates. The solver keeps the requested version on every mesh and records any infeasible design.

| Version | Main change | Degree | Logical gates | Depth |
| --- | --- | ---: | ---: | ---: |
| [V1](Quantum%20estimation%20of%20structural%20compliance/v1.py) | General element rotations and binary indexing | 505 | 289,395 | 232,827 |
| [V2](Quantum%20estimation%20of%20structural%20compliance/v2.py) | Analytical Q4 deformation modes and Fourier indexing | 505 | 96,485 | 36,382 |
| [V3](Quantum%20estimation%20of%20structural%20compliance/v3.py) | Revised mesh indexing and a test for fitting the lowest mode separately | 201 | 27,771 | 12,384 |
| [V4](Quantum%20estimation%20of%20structural%20compliance/v4.py) | Shared address operations and parallel phase rotations | 201 | 23,125 | 9,349 |
| [V5](Quantum%20estimation%20of%20structural%20compliance/v5.py) | Hybrid binary and Fourier mesh indexing | 201 | 21,718 | 9,347 |
| [V6](Quantum%20estimation%20of%20structural%20compliance/v6.py) | V5 circuit with multi-order Chebyshev fitting of selected low eigenvalues | 143 | 15,454 | 6,650 |

Use `plan` to reproduce these counts without simulating the gates.

~~~bash
python "Quantum estimation of structural compliance/main.py" --meshes 8x4 --versions all --methods plan
~~~

## Compare the cost of repeated measurements

On the 16 × 4 cantilever, V6 reduces the polynomial degree from 529 to 229 relative to V5. Each execution uses **56.70% fewer logical gates**, but the probability of accepting a measurement falls from 1.58% to 0.97%.

~~~bash
python "Quantum estimation of structural compliance/main.py" --meshes 16x4 --versions V5 V6 --methods numpy spectral --shots 100000 --seed 2026
~~~

This run simulates 100,000 measurements per method and version. The code also estimates how many measurements would be needed for a nominal 95% confidence interval with a relative half-width of 1%. At that precision, V6 requires 63.7% more measurements on this mesh and still reduces the projected total number of controlled-X (CX) gates by **29.16%**. Compare the `shots_95_one_percent` and `total_cx_95_one_percent` columns in `results.csv`.

Projected CX work fell on 16 of 17 feasible meshes and rose by 16.47% on the 1 × 20 mesh. These projections assume independent, ideal measurements and exclude classical preparation. The study establishes no speed advantage over a direct finite element solve.

## Set up another experiment

The benchmark is a solid, homogeneous cantilever under plane stress. Four-node quadrilateral (Q4) elements are unit squares. The left edge is clamped and a downward force acts at the lower-right node. Changing the number of elements changes the physical dimensions of the beam.

Edit [inputs.py](Quantum%20estimation%20of%20structural%20compliance/inputs.py) to change the defaults, or pass options for one run. For example, `--meshes 4x16 8x8 16x4` compares three geometries with 64 elements each. The solver evaluates every requested combination of mesh, version and method.

Each run creates a numbered folder under `results/`. Start with `results.csv` and check the `status` and `reason` columns. For sampled runs, `compliance` is the ideal estimate and `sampled_C` is the estimate from the simulated measurements.

| Output | Contents |
| --- | --- |
| `settings.json` | Inputs, software versions, base seed and source hashes |
| `results.json` | Design details, circuit resources and numerical results |
| `trials.csv` | Individual timings and, when sampling, seeds and confidence intervals |
| `<mesh>_<version>/` | Case parameters, phase angles and polynomial coefficients |
| `paper_table.tex` | LaTeX tables for the selected cases |

## Verify the implementation

~~~bash
python -m unittest discover -s "Quantum estimation of structural compliance" -p "test_versions.py" -v
~~~

The [solver documentation](Quantum%20estimation%20of%20structural%20compliance/README.md) covers the optional C++17 and Qiskit Aer simulators, the Python interface and the full eight-mesh verification run. Sections 7–9 of the paper describe the comparisons and failure cases. Appendices H–J give the numerical records, sampling procedure and software settings.
