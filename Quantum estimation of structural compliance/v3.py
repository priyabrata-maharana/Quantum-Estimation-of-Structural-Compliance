"""V3. Combined V3C design, optimized indexing and the low-pair filter."""
from collections import Counter
import numpy as np
from . import q4_core as q
from .q4_core import gate, HCOMP, U, V

NAME = "V3"
ARCHITECTURE = "Optimized Fourier input"


def shift(bits,control,direction,from_fourier=False,offset=0):
    """Conditional +/-1. Fuse commuting endpoint rotations on each wire."""
    ops=[]
    pending=Counter()
    def flush(b):
        a=pending.pop(b,0.)
        if abs(a)>1.e-15:
            ops.append(gate('rz',b,angle=a))
    def h(b):
        flush(b)
        ops.append(gate('h',b))
    def phase(a,b,t):
        pending[a]+=t/2
        pending[b]+=t/2
        ops.extend([gate('cx',a,b),gate('rz',b,angle=-t/2),gate('cx',a,b)])
    if not from_fourier:
        for j in range(len(bits)-1,0,-1):
            h(bits[j])
            for k in reversed(range(j)):
                phase(bits[k],bits[j],np.pi/2**(j-k))
    for j in range(1,len(bits)):
        phase(control,bits[j],direction*np.pi/2**j)
        pending[bits[j]]+=offset*np.pi/2**j
    # H CZ H = CX, or H CZ = CX H for a Fourier-basis input.
    flush(bits[0])
    if from_fourier:
        h(bits[0])
    ops.append(gate('cx',control,bits[0]))
    if offset%2:
        ops.append(gate('x',bits[0]))
    for j in range(1,len(bits)):
        for k in range(j):
            phase(bits[k],bits[j],-np.pi/2**(j-k))
        h(bits[j])
    for b in (control,)+tuple(bits):
        flush(b)
    return ops


def build(nx,ny,K,F,ke,eps,max_degree):
    m=q.structured_model(nx,ny,K,F,ke,eps,max_degree)
    L=m.L
    w=[gate('h',U),gate('h',V),gate('x',U)]
    w+=shift(L.x,U,1,offset=L.offset)+[gate('x',U)]
    w+=shift(L.y,V,-1,from_fourier=True)
    w+=q.analytic_basis()+q.mux('ry',(HCOMP,U,V),L.flag,m.theta)
    return q.direct_program(m,w)
