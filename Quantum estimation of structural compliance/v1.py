"""V1. General Givens element basis, multi-controlled shifts and one interval."""
from itertools import combinations
import numpy as np
from . import q4_core as q
from .q4_core import gate, U, V, HCOMP, adjoint as inverse, early_mux as mux

NAME = "V1"
ARCHITECTURE = "Givens + binary shifts"


def mcx(controls,target):
    """H (multi-Z) H. Discard a single global phase common to the whole state."""
    if not controls:
        return [gate('x',target)]
    if len(controls)==1:
        return [gate('cx',controls[0],target)]
    bits=controls+[target]
    ops=[gate('h',target)]
    for size in range(1,len(bits)+1):
        for qs in combinations(bits,size):
            links=[gate('cx',q,qs[-1]) for q in qs[:-1]]
            ops+=links+[gate('rz',qs[-1],angle=-2*np.pi*(-1)**size/2**len(bits))]+links[::-1]
    return ops+[gate('h',target)]

def inc(bits,control):
    result=[]
    for j in reversed(range(len(bits))):
        result+=mcx([control]+bits[:j],bits[j])
    return result

def two_level(a,b,angle):
    """Rotation on local levels a,b. XOR gates make their codes adjacent."""
    diff=a^b
    pivot=diff.bit_length()-1
    changes=[gate('cx',pivot,k) for k in range(3) if k!=pivot and (diff>>k)&1]
    controls=[k for k in range(3) if k!=pivot]
    if (a>>pivot)&1:
        a^=diff^(1<<pivot)
        angle=-angle
    index=sum(((a>>k)&1)<<j for j,k in enumerate(controls))
    theta=np.zeros(4)
    theta[index]=angle
    return changes+mux('ry',controls,pivot,theta)+changes[::-1]

def basis(Vt):
    """Givens QR. Rephase one eigenvector, if needed, to get determinant +1."""
    M=Vt.copy()
    if np.linalg.det(M)<0:
        M[-1]*=-1.
    rotations=[]
    for j in range(7):
        for i in range(7,j,-1):
            a,b=M[i-1,j],M[i,j]
            if abs(b)<1.e-15 and a>=0: continue
            theta=np.arctan2(b,a)
            c,s=np.cos(theta),np.sin(theta)
            M[[i-1,i]]=np.array([[c,s],[-s,c]])@M[[i-1,i]]
            rotations+=two_level(i-1,i,-2*theta)
    assert np.linalg.norm(M-np.eye(8))<1.e-11
    return inverse(rotations)


# Fixed local Q4 data from the original V1 run. Repeated eigenvalues admit
# arbitrary eigenvectors, so pinning these rows makes resource counts portable.
_T=np.array([
    [0.5128931942552579, -0.485758042301751, 0.5128931942552575, -0.003918667045103633, 0.03105381899861051, -0.48575804230175046, 0.031053818998610563, -0.003918667045103574],
    [-0.016924056038706677, -0.05567769038548052, -0.01692405603870658, 0.4606790380160241, -0.5332807844402113, -0.055677690385480594, -0.5332807844402117, 0.46067903801602433],
    [0.334146895262903, 0.3686992258366011, 0.33414689526290264, 0.4034345894704865, 0.2994115316290172, 0.36869922583660103, 0.29941153162901746, 0.40343458947048644],
    [-2.5325225390715596e-17, -0.49999999999999956, -4.849091637690223e-16, 0.49999999999999956, -1.010772585121931e-16, 0.5, 4.132142998814255e-16, -0.4999999999999998],
    [-0.4999999999999998, -6.628295298334323e-16, 0.5000000000000002, 2.492933302600282e-16, 0.5000000000000004, 2.503070308212922e-16, -0.4999999999999996, 2.899727156179341e-16],
    [-2.0001317251584575e-17, -0.4999999999999997, -0.5000000000000003, 3.3064563253232067e-16, 0.4999999999999992, 1.1517830079371878e-16, 2.547894904739373e-16, 0.4999999999999997],
    [-0.5, 0.0, 3.3601778635318324e-16, 0.49999999999999994, -2.88815960972322e-16, -0.5, 0.5000000000000001, 6.417209545460046e-17],
    [-0.35355339059327356, -0.3535533905932736, 0.3535533905932735, -0.35355339059327395, -0.3535533905932739, 0.35355339059327384, 0.3535533905932738, 0.35355339059327384],
])
_THETA=np.array([3.141592653589793, 3.141592653589793, 3.141592653589793, 1.8835630487364423, 1.8835630487364412, 1.4937971861380739, 1.4937971861380728, 0.0])
_BETA=5.7142857142857135

def local_modes(ke):
    # Reuse only if the supplied stiffness is proportional to the archived element.
    ref=_T.T @ np.diag((_BETA/4)*np.cos(_THETA/2)**2) @ _T
    ratio=ke[0,0]/ref[0,0]
    if np.linalg.norm(ke-ratio*ref) <= 5.e-14*np.linalg.norm(ke):
        return _T, _THETA, _BETA*(1. if abs(ratio-1)<1.e-14 else ratio)
    w,A=np.linalg.eigh(ke)
    if w[0] < -1.e-12*w[-1] or w[-1]<=0:
        raise ValueError("Element is not positive semidefinite.")
    if np.linalg.det(A)<0:
        A[:,-1]*=-1
    w[w<1.e-13*w[-1]]=0.
    return A.T, 2*np.arccos(np.sqrt(w/w[-1])), float(4*w[-1])


def build(nx,ny,K,F,ke,eps,max_degree):
    L=q.Layout(nx,ny,early=True)
    T,theta,beta=local_modes(ke)
    m=q.standard_model(L,K,F,theta,beta,eps,max_degree)
    w=[gate('h',U),gate('h',V),gate('x',U)]
    w+=inc(list(L.x),U)+[gate('x',U)]+inverse(inc(list(L.y),V))
    w+=basis(T)+mux('ry',[HCOMP,U,V],L.flag,theta)
    return q.direct_program(m,w)
