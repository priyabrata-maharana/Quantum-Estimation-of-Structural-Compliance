"""Local backends for one chosen circuit. No substitutions between methods."""
import json
from pathlib import Path
from numbers import Integral
import shutil
import subprocess
from time import perf_counter

import numpy as np
from . import q4_core as q

METHODS = ("numpy", "spectral", "cpp", "statevector", "mps", "plan")
GATE_METHODS = frozenset(("numpy", "cpp", "statevector", "mps"))


class Unavailable(RuntimeError):
    """A requested external tool is missing."""


class Limit(ValueError):
    """A calculation would exceed one of the requested resource limits."""


def audit_block(program):
    """Reconstruct the factor on all physical columns and test its adjoint."""
    m=program.model
    L=m.L
    if L.nq>13:
        raise Limit("The dense block audit supports at most 13 qubits.")
    basis=np.arange(1<<L.branch)
    x=(basis>>L.x[0])%(1<<len(L.x))
    y=(basis>>L.y[0])%(1<<len(L.y))
    xmax=L.nx if L.early else 1<<(len(L.x)-1)
    inp=basis[((basis>>L.flag)==0) & ((basis & 6)==0) & (x<xmax)]
    physical=(x[inp]<L.nx) & (y[inp]<=L.ny)
    out=((basis>>L.flag)==0) & (x<xmax) & (y<L.ny)
    cols=np.zeros((len(basis),len(inp)),complex)
    cols[inp,np.arange(len(inp))]=1.
    ops=program.audit_before+program.W+program.audit_after
    try:
        q.evolve(cols,ops)
        A=cols[out][:,physical]
        K=m.K.toarray()
        gram=np.linalg.norm(m.beta*(A.conj().T@A)-K)/np.linalg.norm(K)
        pad=np.linalg.norm(cols[out][:,~physical])
        q.evolve(cols,q.adjoint(ops))
        cols[inp,np.arange(len(inp))]-=1.
        undo=np.linalg.norm(cols)
    finally:
        q.pairs.cache_clear()
    if not np.isfinite([gram,pad,undo]).all() or max(gram,pad,undo)>1.e-9:
        raise ArithmeticError(f"Projected factor check failed. Gram={gram}, padding={pad}, inverse={undo}")
    return dict(gram_error=float(gram),padding_norm=float(pad),inverse_error=float(undo))


def spectrum(m):
    """Evaluate the synthesized phases in the full eigenbasis, without gate replay."""
    if m.K.shape[0]>1024:
        raise Limit("The dense spectral diagnostic supports up to 1024 free components.")
    w,V=np.linalg.eigh(m.K.toarray())
    if w[0]<=0 or w[-1]>m.beta*(1+1.e-10):
        raise ArithmeticError("The spectrum violates the positive contraction assumption.")
    s=np.sqrt(w/m.beta)
    psi=m.phi+np.pi/2
    psi[[0,-1]]-=np.pi/4
    P=q.qsp_imag(s,psi)
    rho=float(np.max(abs(1-s*P/m.gamma)))
    weights=(V.T@m.F)**2/(m.F@m.F)
    p=float(weights@(P*P))
    target=m.gamma*(1-m.filt.residual(s*s))/s
    if abs(p-float(weights@(target*target)))>1.e-9 or not np.isfinite(rho):
        raise ArithmeticError("The spectral response disagrees with the designed polynomial.")
    return p,rho


def write_qasm(program,path):
    """OpenQASM 2 with terminal measurement in the declared marginal order."""
    L=program.model.L
    with Path(path).open("w",encoding="ascii") as dst:
        dst.write('OPENQASM 2.0;\ninclude "qelib1.inc";\n')
        dst.write(f'qreg q[{L.nq}];\ncreg c[{len(L.read)}];\n')
        for op,bits,theta in program.operations():
            arg='' if theta is None else '('+np.format_float_positional(
                float(theta),unique=True,trim='0')+')'
            dst.write(op+arg+' '+','.join(f'q[{i}]' for i in bits)+';\n')
        for j,b in enumerate(L.read):
            dst.write(f'measure q[{b}] -> c[{j}];\n')


def cpp_executable(temp):
    """Compile the supplied independent reader once per batch."""
    gpp=shutil.which("g++")
    if gpp is None:
        raise Unavailable("The cpp method requires a C++17 compiler named g++ on PATH.")
    exe=Path(temp)/"replay"
    if not exe.exists():
        src=Path(__file__).with_name("replay_qasm.cpp")
        subprocess.run([gpp,"-std=c++17","-O3",str(src),"-o",str(exe)],check=True)
    return exe


def build_circuit(program,resources=None):
    """Unmeasured local Qiskit circuit of the selected version only."""
    try:
        from qiskit import QuantumCircuit
    except ImportError as exc:
        raise Unavailable("Install Qiskit to construct a QuantumCircuit.") from exc
    qc=QuantumCircuit(program.model.L.nq)
    for name,bits,a in program.operations():
        if a is None:
            getattr(qc,name)(*bits)
        else:
            getattr(qc,name)(float(a),*bits)
    if resources is not None and (qc.size()!=resources["gates"] or
            dict(qc.count_ops())!=resources["counts"] or qc.depth()!=resources["depth"] or
            qc.depth(lambda inst: len(inst.qubits)==2)!=resources["cx_depth"]):
        raise ArithmeticError("Qiskit and the emitted circuit disagree on resources.")
    return qc


def measured(qc,m):
    """A standard terminal measurement. No simulator-only instructions."""
    from qiskit import ClassicalRegister
    probe=qc.copy()
    c=ClassicalRegister(len(m.L.read),'out')
    probe.add_register(c)
    probe.measure(list(m.L.read),list(c))
    return probe

def aer_backend(method):
    from qiskit_aer import AerSimulator
    opts=dict(precision='double',max_parallel_threads=1)
    if method=='mps':
        opts['matrix_product_state_truncation_threshold']=1.e-22
        return AerSimulator(method='matrix_product_state',**opts)
    if method!='statevector':
        raise ValueError("Choose 'statevector' or 'mps'.")
    return AerSimulator(method='statevector',**opts)

def aer_probabilities(qc,m,method):
    backend=aer_backend(method)
    probe=qc.copy()
    probe.save_probabilities(list(m.L.read),label='readout')
    result=backend.run(probe,shots=1).result()
    if not result.success:
        raise RuntimeError(result.status)
    return np.asarray(result.data(0)['readout'],dtype=float)

def aer_shots(qc,m,shots,method='statevector',seed=2026):
    if not isinstance(shots,Integral) or shots<1:
        raise ValueError("Shots must be a positive integer.")
    backend=aer_backend(method)
    job=backend.run(measured(qc,m),shots=int(shots),seed_simulator=seed)
    result=job.result()
    if not result.success:
        raise RuntimeError(result.status)
    hist=result.get_counts(0)
    accepted=set(m.L.success().tolist())
    successes=sum(int(k) for s,k in hist.items() if int(s,2) in accepted)
    if sum(hist.values())!=shots:
        raise ArithmeticError("Incomplete shot count.")
    p=successes/shots
    z=1.959963984540054
    denom=1+z*z/shots
    center=(p+z*z/(2*shots))/denom
    half=z*np.sqrt(p*(1-p)/shots+z*z/(4*shots**2))/denom
    return dict(method=method,shots=int(shots),seed=seed,successes=successes,
                compliance=m.scale*p,wilson_95=[(center-half)*m.scale,(center+half)*m.scale])

def probability(m,marginal):
    a=np.asarray(marginal,dtype=float)
    if (a.shape!=(1<<len(m.L.read),) or not np.isfinite(a).all() or
            abs(a.sum()-1.)>1.e-7 or a.min() < -1.e-12):
        raise ArithmeticError("Invalid marginal distribution.")
    return float(a[m.L.success()].sum())


def binomial(p,m,shots,seed):
    """Independent ideal Bernoulli trials and a Wilson interval for compliance."""
    k=int(np.random.default_rng(seed).binomial(shots,p))
    phat=k/shots
    z=1.959963984540054
    den=1+z*z/shots
    mid=(phat+z*z/(2*shots))/den
    half=z*np.sqrt(phat*(1-phat)/shots+z*z/(4*shots**2))/den
    return dict(successes=k,compliance=m.scale*phat,
                wilson_95=[m.scale*max(0.,mid-half),m.scale*min(1.,mid+half)])


def launch(method,program,stats,cfg,work,qasm):
    """Prepare a single backend and return a repeatable execution callable."""
    m=program.model
    if method in GATE_METHODS:
        if stats['gates']>cfg['max_gates']:
            raise Limit(f"{stats['gates']} gates exceed max_gates={cfg['max_gates']}.")
        if m.L.nq>cfg['max_qubits']:
            raise Limit(f"{m.L.nq} qubits exceed max_qubits={cfg['max_qubits']}.")
    if method=='numpy':
        def execute():
            state=np.zeros(1<<m.L.nq,dtype=complex)
            state[0]=1.
            try:
                q.evolve(state,program.operations())
                return probability(m,q.marginal(m,state)),None
            finally:
                q.pairs.cache_clear()
    elif method=='cpp':
        if m.L.nq>24:
            raise Limit("The C++ replay supports at most 24 qubits.")
        exe=cpp_executable(work)
        if not qasm.exists():
            write_qasm(program,qasm)
        def execute():
            raw=json.loads(subprocess.check_output([str(exe),str(qasm)],text=True))
            if raw['gates']!=stats['gates'] or raw['qubits']!=m.L.nq:
                raise ArithmeticError("OpenQASM counts disagree with the original stream.")
            return probability(m,raw['marginal']),None
    elif method in ('statevector','mps'):
        try:
            import qiskit_aer
        except ImportError as exc:
            raise Unavailable("This method requires Qiskit and qiskit-aer. Install requirements-aer.txt.") from exc
        qc=build_circuit(program,stats)
        def execute():
            return probability(m,aer_probabilities(qc,m,method)),None
    elif method=='spectral':
        def execute():
            return spectrum(m)
    else:
        raise ValueError(f'Unknown execution method {method!r}.')

    def trial(seed):
        begin=perf_counter()
        p,rho=execute()
        timing=perf_counter()-begin
        if not np.isfinite(p) or not 0<p<=1+1.e-10:
            raise ArithmeticError(f"Invalid success probability {p}.")
        p=min(1.,p)
        out=dict(probability=p,compliance=m.scale*p,execution_s=timing)
        if rho is not None:
            out['max_modal_residual']=rho
        shots=cfg['shots']
        if shots:
            begin=perf_counter()
            if method in ('statevector','mps'):
                sample=aer_shots(qc,m,shots,method,seed)
                kind='Aer counts'
            else:
                sample=binomial(p,m,shots,seed)
                kind='ideal binomial'
            lo,hi=sample['wilson_95']
            out.update(shots=shots,seed=seed,successes=sample['successes'],
                       sample_kind=kind,sampled_C=sample['compliance'],
                       wilson_low=lo,wilson_high=hi,sampling_s=perf_counter()-begin)
        return out
    return trial
