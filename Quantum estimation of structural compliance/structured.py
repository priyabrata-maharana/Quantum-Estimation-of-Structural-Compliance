"""Circuit identities shared by the fixed parallel designs.

These are subroutines only. This module cannot select or build a version.
"""
import numpy as np
from . import q4_core as q
from .q4_core import gate, U, V, HCOMP

def parity(a,b,t):
    # The two endpoint phases are handled separately.
    return [gate('cx',a,b),gate('rz',b,angle=-t/2),gate('cx',a,b)]


def vertical(m):
    """From the Fourier input, merge the ramp and the first inverse-QFT phase."""
    y=m.L.y
    a=y[0]
    ops=[]
    for i in range(1,len(y)):
        b=y[i]
        t=np.pi/2**i
        ops+=[gate('cx',V,b),
              gate('rz',b,angle=t/2),gate('cx',a,b),
              gate('rz',b,angle=t/2)]
    ops.append(gate('cx',V,a))
    ops.extend(gate('cx',a,b) for b in y[1:])
    for i in range(1,len(y)):
        for j in range(1,i):
            ops.extend(parity(y[j],y[i],-np.pi/2**(i-j)))
        ops.append(gate('h',y[i]))
    if len(y)>1:
        ops.insert(0,gate('rz',V,angle=-np.pi/2*(1-2.**(1-len(y)))))
    return ops

def local(m):
    # Leave the final controlled-X in the local eigenbasis until readout.
    # This relabels the two U values in the V=1 sector.
    basis=q.analytic_basis()
    assert basis[-1]==gate('cx',V,U)
    theta=np.array([m.theta[k^(2 if k&4 else 0)] for k in range(8)])
    # The Gray-code multiplexor normally ends with CX(V,flag). Omitting
    # it and reflecting the requested angles in that sector preserves
    # the full flag output for a clean flag input.
    theta[4:]=np.pi-theta[4:]
    mux=q.mux('ry',(HCOMP,U,V),m.L.flag,theta)
    if mux[-1] != gate('cx',V,m.L.flag):
        raise ValueError('Unexpected local mode ordering.')
    return basis[:-1]+mux[:-1]


def pre(m):
    # Pull the leading operations on the vertical register into preparation.
    # The two consecutive H gates on the low bit then cancel.
    first=[op for op in q.preparation(m) if op!=gate('h',m.L.y[0])]
    return first+[gate('rz',bit,angle=-np.pi/2) for bit in m.L.y[1:]]

def parallel_phase(others,spare,branch):
    """All-zero selector. Use spare as a second parity lane, then restore it.

    The spare is one of the tested controls. Both lanes finish at the same
    Gray label before closing. The first (unconditional) term is folded later.
    """
    n=1<<len(others)
    coeff=-2./n
    def cycle(controls):
        labels=[k^(k>>1) for k in range(n)]+[0]
        return [controls[(a^b).bit_length()-1] for a,b in zip(labels,labels[1:])]
    first=cycle(others)
    second=cycle(others[:-1][::-1]+others[-1:])
    seq=[gate('rz',branch,angle=2.+coeff),gate('cx',branch,spare)]
    for j in range(n):
        if j:
            seq.extend([gate('cx',second[j-1],spare)])
        seq.append(gate('rz',spare,angle=coeff))
        if j<n-1:
            seq.extend([gate('cx',first[j],branch),gate('rz',branch,angle=coeff)])
    seq.extend([gate('cx',branch,spare),gate('cx',first[-1],branch)])
    return seq


def phase_restore(bits):
    return [gate('rz', b, angle=-np.pi/2*(1-2.**(i+1-len(bits))))
            for i, b in enumerate(bits[:-1])]


def output_phase(L):
    if L.ylim==1:
        return parallel_phase((L.flag,L.x[-1]),L.y[-1],L.branch)
    # The y range may accept several computational outcomes.
    return q.phase_templates(L)[1]


def audit_input(L,bits):
    return (q.adjoint(phase_restore(bits))+q.fourier(L.y)+[gate('h',L.y[0])]
            +[gate('rz',b,angle=-np.pi/2) for b in L.y[1:]])
