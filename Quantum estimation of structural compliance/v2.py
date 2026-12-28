"""V2. Analytic square-element modes and the original Fourier shifts."""
import numpy as np
from . import q4_core as q
from .q4_core import gate, cp, adjoint, HCOMP, U, V, early_mux as mux

NAME = "V2"
ARCHITECTURE = "Analytic Q4 + Fourier shifts"


def controlled_increment(bits, control):
    """Exact Fourier increment modulo 2**len(bits), conditional on a single bit."""
    # The QFT has no swaps. Output qubit j carries angle 2*pi*x/2**(j+1).
    qft = []
    for j in reversed(range(len(bits))):
        qft.append(gate('h',bits[j]))
        for k in reversed(range(j)):
            qft.extend(cp(bits[k],bits[j],np.pi/2**(j-k)))
    shift = []
    for j,b in enumerate(bits):
        shift.extend(cp(control,b,np.pi/2**j))
    return qft + shift + adjoint(qft)


def fem_oracle(L,theta):
    """Scatter each free node into its four neighboring element slots."""
    w = [gate('h',U), gate('h',V)]
    # Free node (i+1,y) maps to element (i+1-u, y-v).
    w += [gate('x',U)] + controlled_increment(L.x,U) + [gate('x',U)]
    w += adjoint(controlled_increment(L.y,V))
    # Local mode transform T, then mode-dependent flag rotation.
    w += [gate('h',U),gate('h',V),gate('cx',U,HCOMP),gate('cx',U,V)]
    w += mux('ry',[V],U,[0.,-np.pi/2])
    w += mux('ry',[HCOMP,U,V],L.flag,theta)
    return w


def build(nx,ny,K,F,ke,eps,max_degree):
    L=q.Layout(nx,ny,early=True)
    _,theta,emax=q.element_modes(ke)
    m=q.standard_model(L,K,F,theta,4.*emax,eps,max_degree)
    return q.direct_program(m,fem_oracle(L,theta))
