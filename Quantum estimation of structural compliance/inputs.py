"""Edit this file to choose the experiments, then run python main.py.

Every mesh is paired with every version and every method listed here.
A singleton list gives one choice. The solver never changes the version.
"""

MESHES = [(8, 4)]  # Example: [(4, 16), (8, 8), (16, 4)]
VERSIONS = ["V1", "V2", "V3", "V4", "V5", "V6"]
METHODS = ["numpy", "spectral"]  # Also "cpp", "statevector", "mps", "plan"

# Fully solid, linear, plane-stress Q4 cantilever. Each element is a unit square.
YOUNG = 1.0
POISSON = 0.30
THICKNESS = 1.0
LOAD = 1.0                   # Magnitude of the downward tip force

EPS = 2.0e-4                 # Residual tolerance, not a percentage
REPEATS = 1                  # Timed evaluations of each method
SHOTS = 0                    # 0 = ideal probabilities only
SEED = 2026                  # One reproducible child seed per trial
AUDIT_BLOCK = False          # Optional dense matrix check through 13 qubits
EXPORT_QASM = False          # Save a measured OpenQASM 2 circuit per design
MAX_DEGREE = 8191
MAX_QUBITS = 19              # Applies to the gate methods
MAX_GATES = 2_000_000        # Applies to the gate methods
OUTPUT = "results"           # New run_001, run_002, ... under this directory


def settings():
    """A fresh dictionary for the CLI, notebooks and Python API."""
    return dict(meshes=MESHES[:], versions=VERSIONS[:], methods=METHODS[:],
                young=YOUNG, poisson=POISSON, thickness=THICKNESS, load=LOAD,
                eps=EPS, repeats=REPEATS, shots=SHOTS, seed=SEED,
                audit_block=AUDIT_BLOCK, export_qasm=EXPORT_QASM,
                max_degree=MAX_DEGREE, max_qubits=MAX_QUBITS, max_gates=MAX_GATES)
