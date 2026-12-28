"""V5. Hybrid binary/Fourier horizontal address with parallel projectors.

The hybrid_program function is also the sole circuit constructor of V6.
It depends on the supplied phase sequence, never on another solver.
"""
import numpy as np
from . import q4_core as q
from . import structured as s
from .q4_core import gate, adjoint, U, V
from .structured import phase_restore

NAME = "V5"
ARCHITECTURE = "Hybrid + parallel projectors"


def carry_ops(low, flag, odd, after_xor=False):
    """On flag |0>, write the required carry code with unit positive amplitude.

    Inputs are corner u and the low address bit a. The word between the
    forward and inverse carry circuits has low bit a XOR u. When the address
    offset plus one is even, change the inverse truth table accordingly.
    """
    if odd:
        signs = (1, 1, 1, 1)          # 1 - (1-u)*a on both sides
    elif after_xor:
        signs = (1, 1, -1, -1)        # u*(a XOR u) with the updated bit
    else:
        signs = (1, -1, 1, -1)        # u*(1-a) with the original bit
    seq = []
    for j, sign in enumerate(signs):
        seq.append(gate('ry', flag, angle=sign*np.pi/4))
        if j < 3:
            seq.append(gate('cx', (low, U, low)[j], flag))
    return seq


def upper_shift(bits, flag, k):
    """Shift the high word by k-flag. Address-only corrections are deferred."""
    n = len(bits)
    if n == 1:
        # This bit participates in the output test. Correct it immediately.
        return [gate('cx', flag, bits[0])] + ([gate('x', bits[0])] if k % 2 else [])
    p = bits[0]
    seq = []
    for i in range(n-1, 0, -1):
        seq.append(gate('h', bits[i]))
        for j in range(i-1, 0, -1):
            seq.extend(s.parity(bits[j], bits[i], np.pi/2**(i-j)))
    # Each Fourier target visits its XOR with p, p XOR flag and flag.
    # Start on the highest target so the first two columns overlap the carry.
    targets = range(n-1, 0, -1)
    for i in targets:
        seq.append(gate('rz', bits[i], angle=(k-.5)*np.pi/2**i))
    for j, control in enumerate((p, flag, p, flag)):
        if j == 2:
            seq.append(gate('rz', flag, angle=-np.pi/2*(1-2.**(1-n))))
        for i in targets:
            seq.append(gate('cx', control, bits[i]))
            if j < 3:
                sign = (-1, (-1)**k, 1)[j]
                seq.append(gate('rz', bits[i], angle=sign*np.pi/2**(i+1)))
    seq.append(gate('cx', flag, p))
    for i in range(1, n):
        for j in range(1, i):
            seq.extend(s.parity(bits[j], bits[i], -np.pi/2**(i-j)))
        seq.append(gate('h', bits[i]))
    return seq


def hybrid_horizontal(m):
    """Binary low bit and Fourier high bits with a clean borrowed flag."""
    L = m.L
    if len(L.x) == 1:
        return [gate('cx',U,L.x[0]),gate('x',L.x[0])]
    low, high = L.x[0], L.x[1:]
    h, r = divmod(L.offset+1, 2)
    return (carry_ops(low, L.flag, r)
            + [gate('cx', U, low)]
            + upper_shift(high, L.flag, h+r)
            + adjoint(carry_ops(low, L.flag, r, after_xor=True)))


def horizontal_restore(L):
    """Recover ordinary address ordering and phase convention once at output."""
    if len(L.x) == 1:
        return []
    h, r = divmod(L.offset+1, 2)
    high = L.x[1:]
    seq = [gate('x', L.x[0])] if r else []
    if len(high) > 1 and (h+r) % 2:
        seq.append(gate('x', high[0]))
    return seq + phase_restore(high)


def input_parallel(L):
    """Two equal Gray walks. The v register is restored before the next oracle."""
    r, spare = L.branch, V
    controls = (U, L.x[-1], L.flag)
    path = [controls[j] for j in (0, 1, 0, 2, 0, 1, 0)]
    coeff = -0.25
    seq = [gate('rz', r, angle=2+coeff), gate('cx', r, spare),
           gate('rz', spare, angle=coeff)]
    for b in path:
        for target in (r, spare):
            seq += [gate('cx', b, target), gate('rz', target, angle=coeff)]
    seq += [gate('cx', r, spare), gate('cx', L.flag, r)]
    return seq


def hybrid_program(m):
    """Fixed V5 gate pattern. V6 changes the polynomial and angles only."""
    L=m.L
    w=[gate('h',U),gate('h',V)]+hybrid_horizontal(m)+s.vertical(m)+s.local(m)
    end=[gate('cx',V,U)]+horizontal_restore(L)+phase_restore(L.y)
    phases=(input_parallel(L),s.output_phase(L))
    return q.Program(m,s.pre(m),w,phases,end,True,s.audit_input(L,L.x[1:]),end)


def build(nx,ny,K,F,ke,eps,max_degree):
    return hybrid_program(q.structured_model(nx,ny,K,F,ke,eps,max_degree))
