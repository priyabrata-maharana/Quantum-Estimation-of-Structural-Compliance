"""Shared mechanics, low-order filters, phase synthesis and logical gates.

There is no version or backend dispatch here. Each v*.py constructs one
Program. Resource counting, replay and export consume the same stream.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
from scipy.fft import dct
from scipy.linalg import hadamard
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, spsolve


def size_check(nx, ny):
    if not all(isinstance(k, Integral) and not isinstance(k, bool) and k>0 for k in (nx,ny)):
        raise ValueError("Nx and Ny must be positive integers.")
    return int(nx), int(ny)

def element(E=1.,nu=.3,t=1.):
    # Local order (u,v) = (0,0), (1,0), (0,1), (1,1). x,y per node.
    if E <= 0 or t <= 0 or not (-1 < nu < .5):
        raise ValueError('Require E,t > 0 and -1 < nu < 0.5')
    D=E/(1-nu**2)*np.array([[1.,nu,0.],[nu,1.,0.],[0.,0.,(1-nu)/2]])
    sx=np.array([-1.,1.,-1.,1.])
    sy=np.array([-1.,-1.,1.,1.])
    ke=np.zeros((8,8))
    for xi in (-1/np.sqrt(3),1/np.sqrt(3)):
        for eta in (-1/np.sqrt(3),1/np.sqrt(3)):
            # det(J) = 1/4 for a unit square
            dx=.5*sx*(1+sy*eta)
            dy=.5*sy*(1+sx*xi)
            B=np.zeros((3,8))
            B[0,0::2]=B[2,1::2]=dx
            B[1,1::2]=B[2,0::2]=dy
            ke += (t/4)*(B.T@D@B)
    return (ke+ke.T)/2

def assemble(nx=8,ny=4,E=1.,nu=.3,t=1.,P=1.):
    nx,ny = size_check(nx,ny)
    if nx<1 or ny<1 or P<=0:
        raise ValueError('Positive mesh sizes and load magnitude required')
    ke=element(E,nu,t)
    x,y=np.meshgrid(np.arange(nx),np.arange(ny))
    origins=(y*(nx+1)+x).reshape(-1,1)
    nodes=origins+np.array([0,1,nx+1,nx+2])
    edof=(2*nodes[...,None]+np.arange(2)).reshape(-1,8)
    rows=np.repeat(edof,8,axis=1).ravel()
    cols=np.tile(edof,(1,8)).ravel()
    n=2*(nx+1)*(ny+1)
    K=coo_matrix((np.tile(ke.ravel(),nx*ny),(rows,cols)),shape=(n,n)).tocsr()
    free=np.arange(n).reshape(ny+1,nx+1,2)[:,1:,:].ravel()
    F=np.zeros(n)
    F[2*nx+1]=-P
    return K[free][:,free].tocsc(), F[free], ke

def classical(K,F):
    """Sparse direct FEM reference. Do not retain the displacement vector."""
    return float(F @ spsolve(K,F))


def lowest_pair(K):
    """Compute only spectral data for polynomial design, never compliance."""
    if K.shape[0] <= 512:
        w = np.linalg.eigvalsh(K.toarray())
        return w[:2],float(w[-1])
    start = np.random.default_rng(13).normal(size=K.shape[0])
    w = eigsh(K, k=2, sigma=0., which='LM', v0=start, tol=1.e-12,
              return_eigenvectors=False)
    return np.sort(w),None

# %% design
def logcosh(x):
    return np.logaddexp(x,-x)-np.log(2.)

@dataclass
class Filter:
    name: str
    m: int
    n: int
    g: float
    eta: float
    bound: float
    standard_degree: int

    @property
    def degree(self):
        return 2*self.m-1

    def residual(self,z):
        z=np.asarray(z,dtype=float)
        u=(self.g-z)/(1-self.g)
        a0=2*np.arctanh(np.sqrt(self.g))
        def normalized(j):
            # T_j(1+2u). Use a stable expression inside and outside [-1,1].
            angle=2*np.arcsin(np.sqrt(np.clip(-u,0,1)))
            h=2*np.arcsinh(np.sqrt(np.maximum(u,0)))
            return np.where(u>0,np.exp(logcosh(j*h)-logcosh(j*a0)),
                            np.cos(j*angle)*np.exp(-logcosh(j*a0)))
        return (normalized(self.m)-self.eta*normalized(self.n))/(1.-self.eta)


def two_mode_filter(z1,z2,eps=2.e-4,margin=.99,max_degree=8191):
    """Choose the shorter certified degree in this two-filter family."""
    if not (0 < eps < 1 and 0 < margin < 1 and 0 < z1 <= z2 <= 1+1e-10):
        raise ValueError("Invalid tolerance, margin or normalized eigenvalues.")
    g0=margin**2*z1
    a=2*np.arctanh(np.sqrt(g0))
    m0=int(np.ceil(np.arccosh(1/eps)/a))
    base=Filter('standard',m0,0,g0,0.,float(np.exp(-logcosh(m0*a))),2*m0-1)
    limit=(max_degree+1)//2
    def standard():
        if base.m>limit:
            raise ValueError(f"Standard degree {base.degree} exceeds max_degree={max_degree}. "
                             "Increase the limit or try a smaller mesh.")
        return base

    g=margin**2*z2
    if g<=z1:
        return standard()
    # eta = B_m(z1)/B_n(z1). For each n the bound decreases with m.
    a0=2*np.arctanh(np.sqrt(g))
    a1=2*np.arcsinh(np.sqrt((g-z1)/(1-g)))
    cap=min(limit,m0-1)
    if cap<1:
        return standard()
    js=np.arange(cap+1)
    l0=logcosh(js*a0)
    lr=logcosh(js*a1)-l0
    def candidate(m):
        t=lr[m]-lr[:m]
        eta=np.exp(t)
        with np.errstate(divide='ignore',invalid='ignore'):
            b=(np.exp(-l0[m])+eta*np.exp(-l0[:m]))/(-np.expm1(t))
        b=np.where((t<0) & np.isfinite(b),b,np.inf)
        n=int(np.argmin(b))
        return Filter('gap',m,n,g,float(eta[n]),float(b[n]),base.degree)
    if candidate(cap).bound>eps:
        return standard()
    lo,hi=1,cap
    while lo<hi:
        mid=(lo+hi)//2
        if candidate(mid).bound<=eps:
            hi=mid
        else:
            lo=mid+1
    return candidate(lo)


def inverse_polynomial(delta, residual=2e-4, budget=.99, max_degree=8191):
    """Return odd Chebyshev coefficients (T1,T3,...), scale and residual bound.

    g(x)=[1-T_m((1+a^2-2x^2)/(1-a^2))/T_m((1+a^2)/(1-a^2))]/x.
    The removable pole at x=0 cancels algebraically. We sample at nonzero
    Chebyshev roots, and scale the coefficient 1-norm to ensure boundedness.
    """
    if not (0 < delta < 1 and 0 < residual < 1 and 0 < budget < 1):
        raise ValueError('Cutoff, residual and coefficient budget must lie in (0,1)')
    s=2*np.arctanh(delta)
    m=int(np.ceil(np.arccosh(1/residual)/s))
    if 2*m-1 > max_degree:
        raise ValueError(f"Required degree {2*m-1} exceeds max_degree={max_degree}.")
    bound=1/np.cosh(m*s)
    n=2*m
    x=np.cos((np.arange(n)+.5)*np.pi/n)
    y=1+2*(delta**2-x**2)/(1-delta**2)
    scaled_T=np.empty_like(y)
    reg=y<=1.
    scaled_T[reg]=bound*np.cos(m*np.arccos(np.maximum(-1,y[reg])))
    scaled_T[~reg]=bound*np.cosh(m*np.arccosh(y[~reg]))
    c=dct((1-scaled_T)/x,type=2)[1::2]/n
    gamma=budget/np.sum(np.abs(c))
    return gamma*c, float(gamma), float(bound)


def odd_coefficients(filt):
    # The 2m Chebyshev roots exclude zero. The quotient has degree 2m-1.
    n=2*filt.m
    x=np.cos((np.arange(n)+.5)*np.pi/n)
    odd=dct((1-filt.residual(x*x))/x,type=2)[1::2]/n
    if not np.isfinite(odd).all() or np.linalg.norm(odd,1)==0.:
        raise ArithmeticError("Ill-resolved reciprocal polynomial.")
    return odd

# %% synthesis
def angles(reduced):
    """Symmetric W(x) phases, from the central pair to the endpoints."""
    return np.r_[reduced[::-1],reduced]

def qsp_imag(x,psi):
    """Imaginary top-left response of Z(psi_0) W Z(psi_1) ... W Z(psi_d).
    W=[[x,i*s],[i*s,x]], s=sqrt(1-x^2), Z(t)=diag(exp(it),exp(-it)).
    """
    x=np.asarray(x)
    s=1j*np.sqrt(np.maximum(0.,(1-x)*(1+x)))
    z=np.exp(1j*psi)
    p=np.full_like(x,z[0],dtype=complex)
    q=np.zeros_like(p)
    for h in z[1:]:
        p,q=(p*x+q*s)*h,(p*s+q*x)*h.conjugate()
    return p.imag

def synthesize(c,tol=2e-12,limit=200):
    """Fixed point from Dong et al., arXiv:2209.10162. Refuse silent failure."""
    m=len(c)
    # The odd response on half of 2m Chebyshev roots fixes the full polynomial.
    x=np.cos((np.arange(m)+.5)*np.pi/(2*m))
    reduced=np.zeros(m)
    for it in range(1,limit+1):
        psi=angles(reduced)
        f=qsp_imag(x,psi)
        response=dct(np.r_[f,-f[::-1]],type=2)[1::2]/(2*m)
        err=c-response
        if np.linalg.norm(err,1) < tol:
            # D=diag(1,i).  W=D [[x,s],[s,-x]] D.  Strip overall i^d.
            # For odd d, the real part in this convention gives +/- Im in W.
            phi=psi-np.pi/2
            phi[[0,-1]]+=np.pi/4
            return phi,psi,it,float(np.linalg.norm(err,1))
        reduced += .5*err
    raise RuntimeError('Phase iteration failed. Reduce the coefficient budget.')


def phase_solution(filt):
    c=odd_coefficients(filt)
    # A smaller coefficient budget trades success probability for convergence.
    for budget in (.99,.85,.65,.4):
        gamma=float(budget/np.linalg.norm(c,1))
        try:
            phi,_,it,err=synthesize(c*gamma)
        except RuntimeError:
            continue
        return gamma,phi,c*gamma,it,err
    raise ArithmeticError("Phase synthesis failed its coefficient tolerance.")


@dataclass(frozen=True)
class Layout:
    """V1/V2 use plain range tests. V3 and later use an offset on x."""
    nx: int
    ny: int
    early: bool = False

    def __post_init__(self):
        nx,ny=size_check(self.nx,self.ny)
        # Early addresses cover the last node plus overflow modulo the register.
        bx,by=(nx.bit_length(),ny.bit_length()) if self.early else (
            (nx-1).bit_length()+1,(ny-1).bit_length()+1)
        x=tuple(range(3,3+bx))
        y=tuple(range(3+bx,3+bx+by))
        flag,branch=y[-1]+1,y[-1]+2
        lx=(nx & -nx).bit_length()-1 if self.early else bx-1
        ly=(ny & -ny).bit_length()-1
        xv=nx>>lx if self.early else 1
        offset=0 if self.early else (1<<(bx-1))-nx
        for key,value in dict(nx=nx,ny=ny,x=x,y=y,flag=flag,branch=branch,
                nq=branch+1,offset=offset,xcheck=x[lx:],ycheck=y[ly:],
                xlim=xv,ylim=ny>>ly,input_controls=(1,2)+x[lx:]+(flag,),
                read=x[lx:]+y[ly:]+(flag,branch)).items():
            object.__setattr__(self,key,value)

    def success(self):
        """Little-endian marginal. Both flag and branch must be zero."""
        return (np.arange(self.xlim)[None,:]+
                (np.arange(self.ylim)[:,None]<<len(self.xcheck))).ravel()


HCOMP,U,V=0,1,2

def element_modes(ke):
    """Analytic mode transform for a square isotropic plane-stress Q4."""
    # First H on each corner bit. This leaves two coupled index pairs,
    # (2,5) and (3,4). Two CNOTs make both pairs differ only in bit u.
    T = np.kron(hadamard(4)/2., np.eye(2))
    perm = np.array([k ^ (5 if k & 2 else 0) for k in range(8)])
    T = T[perm, :]
    for low, high in [(4,6),(5,7)]:
        T[[low,high]] = np.array([[1.,1.],[-1.,1.]]) @ T[[low,high]] / np.sqrt(2)
    diag = T @ ke @ T.T
    w = np.diag(diag).copy()
    if not np.allclose(diag,np.diag(w),rtol=0,atol=1e-12*w.max()) or w.min() < -1e-12*w.max():
        raise ValueError("This basis requires a square isotropic Q4 element")
    w[np.abs(w)<1e-12*w.max()] = 0.
    theta = 2*np.arccos(np.sqrt(w/w.max()))
    return T, theta, float(w.max())


@dataclass
class Model:
    L: Layout
    K: object
    F: np.ndarray
    theta: np.ndarray
    beta: float
    filt: object
    gamma: float
    phi: np.ndarray
    coefficients: np.ndarray
    iterations: int
    phase_error: float
    design: dict

    @property
    def scale(self):
        return float((self.F @ self.F)/(self.beta*self.gamma**2))


def standard_model(L,K,F,theta,beta,eps,max_degree):
    """Original V1/V2 one-interval reciprocal, with the 0.99 budget."""
    w,largest=lowest_pair(K)
    if w[0]<=0 or (largest is not None and largest>beta*(1+1e-10)):
        raise ArithmeticError("The physical spectrum violates the block normalization.")
    delta=float(.99*np.sqrt(w[0]/beta))
    c,gamma,bound=inverse_polynomial(delta,eps,.99,max_degree)
    phi,_,it,err=synthesize(c)
    filt=Filter('standard',len(c),0,delta**2,0.,bound,len(phi)-1)
    return Model(L,K,F,theta,beta,filt,gamma,phi,c,it,err,
                 dict(requested=1,fitted=0,eigenvalues=[float(w[0])],orders=[len(c)]))


def structured_model(nx,ny,K,F,ke,eps,max_degree):
    """The original unscaled spectral rule shared by V3, V4 and V5."""
    L=Layout(nx,ny)
    _,theta,emax=element_modes(ke)
    beta=4*emax
    pair,largest=lowest_pair(K)
    if pair[0]<=0 or (largest is not None and largest>beta*(1+1e-10)):
        raise ArithmeticError("The physical spectrum violates the block normalization.")
    filt=two_mode_filter(*list(pair/beta),eps=eps,max_degree=max_degree)
    gamma,phi,c,it,err=phase_solution(filt)
    gap=filt.name=='gap'
    return Model(L,K,F,theta,beta,filt,gamma,phi,c,it,err,
          dict(requested=2,fitted=int(gap),eigenvalues=pair.tolist(),
               orders=[filt.n,filt.m] if gap else [filt.m],eta=filt.eta))


def gate(name, *qubits, angle=None):
    return (name, tuple(qubits), None if angle is None else float(angle))


def adjoint(ops):
    return [(op, bits, -a if a is not None else None) for op,bits,a in reversed(ops)]


def mux(axis,controls,target,angles):
    """Walsh transform, then a cyclic Gray path over the nonzero rotations."""
    angles=np.array(angles,float,copy=True)
    n=1<<len(controls)
    if len(angles)!=n or axis not in ('ry','rz'):
        raise ValueError("Inconsistent multiplexor.")
    stride=1
    while stride<n:
        groups=angles.reshape(-1,2*stride)
        left,right=groups[:,:stride].copy(),groups[:,stride:].copy()
        groups[:,:stride]=left+right
        groups[:,stride:]=left-right
        stride*=2
    angles/=n
    out=[]
    current=0
    def walk(destination):
        nonlocal current
        delta=current^destination
        while delta:
            bit=delta & -delta
            out.append(gate('cx',controls[bit.bit_length()-1],target))
            delta^=bit
        current=destination
    for j in range(n):
        idx=j^(j>>1)
        if abs(angles[idx])>1.e-15:
            walk(idx)
            out.append(gate(axis,target,angle=float(angles[idx])))
    walk(0)
    return out

def cp(c, t, angle):
    """Controlled phase, up to a single global phase."""
    return [gate('rz',c,angle=angle/2),gate('rz',t,angle=angle/2),
            gate('cx',c,t),gate('rz',t,angle=-angle/2),gate('cx',c,t)]


def fourier(bits):
    """Forward QFT in the no-swap convention, used by the block audit."""
    seq=[]
    for j in reversed(range(len(bits))):
        seq.append(gate('h',bits[j]))
        for k in reversed(range(j)):
            seq.extend(cp(bits[k],bits[j],np.pi/2**(j-k)))
    return seq


def early_mux(axis, controls, target, angles):
    """Uniformly controlled Ry or Rz. The first control is least significant."""
    n = 1 << len(controls)
    if n != len(angles):
        raise ValueError("Wrong number of selector angles")
    # The original cyclic CNOT path is unchanged. Large range selectors
    # contain only +/-2 and admit an exact fast Walsh transform in binary.
    walsh = None
    if n > 64:
        walsh = np.array(angles, dtype=float, copy=True)
        stride = 1
        while stride < n:
            pair = walsh.reshape(-1, 2*stride)
            left, right = pair[:, :stride].copy(), pair[:, stride:].copy()
            pair[:, :stride], pair[:, stride:] = left+right, left-right
            stride *= 2
        walsh /= n
    out = []
    for j in range(n):
        g = j ^ (j >> 1)
        h = (j+1) % n
        g_next = h ^ (h >> 1)
        t = walsh[g] if walsh is not None else sum(
            (-1)**((g & k).bit_count()) * v for k,v in enumerate(angles))/n
        if abs(t)>1e-15:
            out.append(gate(axis,target,angle=t))
        if n>1:
            out.append(gate('cx',controls[(g ^ g_next).bit_length()-1],target))
    return out


def analytic_basis():
    return [gate('h',U),gate('h',V),gate('cx',U,HCOMP),
            gate('cx',U,V)]+mux('ry',(V,),U,[0.,-np.pi/2])


def phase_templates(L):
    """Two selectors. Omit low address bits only if they never affect validity."""
    rotation=early_mux if L.early else mux
    inc=L.input_controls
    in_angles=np.full(1 << len(inc),2.)
    in_angles[4*np.arange(L.xlim)]=-2.
    outc=L.xcheck+L.ycheck+(L.flag,)
    out_angles=np.full(1 << len(outc),2.)
    out_angles[L.success()]=-2.
    return (rotation('rz',inc,L.branch,in_angles),
            rotation('rz',outc,L.branch,out_angles))


def preparation(m):
    L=m.L
    start=[gate('x',HCOMP)]
    start.extend(gate('x',bit) for j,bit in enumerate(L.x) if ((L.nx-1)>>j)&1)
    if not L.early:
        start.extend(gate('h',b) for b in L.y)
    return start+[gate('h',L.branch)]


@dataclass
class Program:
    """One fixed gate decomposition and its numerical parameters.

    audit_before and audit_after convert one W to physical coordinates for
    verification only. They never enter the cost or the actual gate stream.
    """
    model: Model
    start: list
    W: list
    phases: tuple
    end: list
    fold: bool
    audit_before: list
    audit_after: list

    def __post_init__(self):
        m=self.model
        if len(m.phi)!=m.filt.degree+1 or not np.isfinite(m.phi).all():
            raise ArithmeticError("Invalid phase sequence.")
        m.phi.setflags(write=False)
        self.Wdag=adjoint(self.W)
        if self.fold:
            for phase in self.phases:
                if phase[0][:2] != ('rz',(m.L.branch,)):
                    raise ArithmeticError("Unexpected unconditional phase.")

    def operations(self):
        """All preparations, QSVT steps and final corrections in time order."""
        m=self.model
        yield from self.start
        angle=-2.*m.phi[0]
        for j,phi in enumerate(m.phi):
            if j:
                yield from (self.W if j%2 else self.Wdag)
            elif self.fold:
                continue
            template=self.phases[j%2]
            if self.fold:
                angle+=template[0][2]*phi
            for op,bits,a in template[int(self.fold):]:
                yield op,bits,None if a is None else float(a*phi)
        if self.fold:
            yield gate('rz',m.L.branch,angle=angle)
        yield gate('h',m.L.branch)
        yield from self.end

    def resources(self):
        d=self.model.filt.degree
        ip,op=[len(t)-int(self.fold) for t in self.phases]
        ends=len(self.start)+len(self.end)+1+int(self.fold)
        expected=d*len(self.W)+((d+1)//2-int(self.fold))*ip+((d+1)//2)*op+ends
        result=metrics(self.model.L.nq,self.operations())
        if expected!=result['gates']:
            raise ArithmeticError("Repeated-block counts disagree with the primitive stream.")
        return dict(result,gates_per_encoding=len(self.W),input_phase_gates=ip,
                    output_phase_gates=op,end_gates=ends)


def direct_program(m,W):
    before=[] if m.L.early else fourier(m.L.y)
    return Program(m,preparation(m),W,phase_templates(m.L),[],False,before,[])


def metrics(nq,seq):
    depth=[0]*nq
    two=[0]*nq
    c=Counter()
    for name,bits,a in seq:
        c[name]+=1
        for counter in ([depth,two] if len(bits)==2 else [depth]):
            new=1+max(counter[i] for i in bits)
            for i in bits:
                counter[i]=new
    return dict(gates=sum(c.values()),cx=c['cx'],depth=max(depth),
                cx_depth=max(two),counts=dict(c))


def marginal(m,state):
    addr=np.arange(state.size)
    labels=sum(((addr>>b)&1)<<k for k,b in enumerate(m.L.read))
    return np.bincount(labels,weights=abs(state)**2,minlength=1<<len(m.L.read))


@lru_cache(maxsize=128)
def pairs(width, bits):
    t = bits[-1]
    loc = np.arange(width)
    idx = loc[(loc & (1<<t)) == 0]
    if len(bits)==2:
        idx = idx[(idx & (1<<bits[0])) != 0]
    return idx, idx + (1<<t)


def evolve(state,sequence):
    """Apply primitive matrices to a statevector or batch of columns in place."""
    for op,bits,a in sequence:
        # Qiskit uses bit 0 as the least significant qubit.
        i,j = pairs(len(state),bits)
        if op in ("cx","x"):
            state[i],state[j] = state[j],state[i]
        elif op=="rz":
            rot = np.exp(0.5j*a)
            state[i] *= rot.conjugate()
            state[j] *= rot
        elif op=="ry":
            c,s = np.cos(a/2), np.sin(a/2)
            x,y = state[i],state[j]
            state[i] = c*x-s*y
            state[j] = s*x+c*y
        elif op=="h":
            x,y = state[i],state[j]
            state[i] = (x+y)/np.sqrt(2)
            state[j] = (x-y)/np.sqrt(2)
        else:
            raise ValueError(op)
    return state


def audit_response(filt, gamma, c, err, z, eps):
    """Reconstruct the residual of the actual scaled odd polynomial by DCT-I.

    On [g,1] the residual is degree m in z. Evaluate it at the m+1 extrema
    of the mapped Chebyshev basis. Check ALL supplied small eigenvalues too.
    This is a floating-point diagnostic, not directed interval arithmetic.
    """
    if not np.isfinite(gamma) or gamma <= 0 or len(c) != filt.m:
        raise ArithmeticError("Invalid polynomial dimensions or scale.")
    full = np.zeros(2*len(c))
    full[1::2] = c
    def response(t):
        s = np.sqrt(t)
        return 1 - s*np.polynomial.chebyshev.chebval(s, full)/gamma
    t = filt.g + (1-filt.g)*np.sin(np.arange(filt.m+1)*np.pi/(2*filt.m))**2
    re = dct(response(t), type=1)/filt.m
    re[[0,-1]] *= 0.5
    inside = float(np.linalg.norm(re,1))
    low = float(np.max(abs(response(z))))
    budget = float(np.linalg.norm(c,1))
    check = max(inside,low)+err/gamma
    if not np.all(np.isfinite([check, low, inside, budget, err])) or budget+err >= 1:
        raise ArithmeticError("Response or coefficient budget is invalid.")
    if check > eps + 1.e-12:
        raise ArithmeticError(f"Post-synthesis residual estimate {check:g} exceeds {eps:g}.")
    return dict(interval_l1=inside, low_max=low, phase_term=err/gamma,
                residual_estimate=check, coefficient_l1=budget)
