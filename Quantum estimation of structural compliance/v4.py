"""V4. Shared parities and two parallel projector targets (V4P)."""
import numpy as np
from . import q4_core as q
from . import structured as s
from .q4_core import gate, U, V
from .structured import parity

NAME = "V4"
ARCHITECTURE = "Parity + parallel projectors"


def horizontal(m):
    """Shift x by offset+1-u with diagonal input and output phases removed."""
    x=m.L.x
    c=1+m.L.offset
    if len(x)==1:
        return [gate('cx',U,x[0]),gate('x',x[0])]
    ops=[]
    for i in range(len(x)-1,0,-1):
        ops.append(gate('h',x[i]))
        for j in range(i-1,0,-1):
            ops.extend(parity(x[j],x[i],np.pi/2**(i-j)))
    # Compute three parity terms for each high target, then restore it.
    # Stagger the first controls so two columns can run concurrently.
    a=x[0]
    targets=list(range(1,len(x)))
    if len(x)==4:
        targets=[2,1,3]
    for i in targets:
        ops.append(gate('rz',x[i],angle=(c-.5)*np.pi/2**i))
    for k in range(4):
        for pos,i in enumerate(targets):
            b=x[i]
            t=np.pi/2**i
            first_a=pos%2!=0
            ops.append(gate('cx',a if first_a^(k%2==1) else U,b))
            if k<3:
                sign=(-1)**c if k==1 else (-1)**(first_a+(k//2))
                ops.append(gate('rz',b,angle=sign*t/2))
    ops.append(gate('cx',U,a))
    for i in range(1,len(x)):
        for j in range(1,i):
            ops.extend(parity(x[j],x[i],-np.pi/2**(i-j)))
        ops.append(gate('h',x[i]))
    if len(x)>1:
        ops.insert(0,gate('rz',U,angle=-np.pi/2*(1-2.**(1-len(x)))))
    return ops


def recover(m):
    out=[gate('cx',V,U)]
    if len(m.L.x)>1 and (m.L.offset+1)%2:
        out.append(gate('x',m.L.x[0]))
    return out


def build(nx,ny,K,F,ke,eps,max_degree):
    m=q.structured_model(nx,ny,K,F,ke,eps,max_degree)
    L=m.L
    w=[gate('h',U),gate('h',V)]+horizontal(m)+s.vertical(m)+s.local(m)
    first=s.parallel_phase((U,V,L.x[-1]),L.flag,L.branch)
    end=recover(m)+s.phase_restore(L.x)+s.phase_restore(L.y)
    return q.Program(m,s.pre(m),w,(first,s.output_phase(L)),end,True,
                     s.audit_input(L,L.x),end)
