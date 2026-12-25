"""The decimation of a semi-infinite lead with 32 digits.

At an energy close to a state of the end of the lead the surface Green's
function is large, of size 1/|E-E0|, and the decimation loses about the
square of that size of its digits. With 16 digits a selfenergy of 1e7 hoppings
can be wrong by a tenth of a hopping, and it still solves its Dyson equation
to roundoff, so no check of the result sees it. Here each number is the
unevaluated sum of two doubles (hi,lo), which is right on every platform,
while the long double of numpy is a plain double on some of them.

A complex matrix is stored as the real one [Re,Im], the first half of the
columns of [[Re,-Im],[Im,Re]], and a product or a solution only needs the
whole matrix of its first factor."""
import numpy as np
from numba import jit


@jit(nopython=True, cache=True)
def _add(ah,al,bh,bl):
    """(ah,al) + (bh,bl)"""
    s = ah+bh
    v = s-ah
    e = (ah-(s-v)) + (bh-v) + (al+bl) # what the sum lost, and the low parts
    h = s+e
    return h,e-(h-s)


@jit(nopython=True, cache=True)
def _mul(ah,al,bh,bl):
    """(ah,al) * (bh,bl)"""
    p = ah*bh
    c = 134217729.*ah # Dekker's split in two halves of 26 bits, 2^27 + 1
    a1 = c-(c-ah)
    a2 = ah-a1
    c = 134217729.*bh
    b1 = c-(c-bh)
    b2 = bh-b1
    e = ((a1*b1-p) + a1*b2 + a2*b1) + a2*b2 # what the product lost
    e = e + (ah*bl + al*bh)
    h = p+e
    return h,e-(h-p)


@jit(nopython=True, cache=True)
def _add_row(fh,fl,xh,xl,yh,yl):
    """y = y + f x, for a number f and two rows x and y"""
    for j in range(len(xh)):
        h,e = _mul(fh,fl,xh[j],xl[j])
        yh[j],yl[j] = _add(yh[j],yl[j],h,e)


@jit(nopython=True, cache=True)
def _matmul(ah,al,bh,bl):
    """The product of two matrices"""
    (n,m,l) = (ah.shape[0],bh.shape[1],bh.shape[0])
    ch,cl = np.zeros((n,m)),np.zeros((n,m))
    for i in range(n):
        for k in range(l): _add_row(ah[i,k],al[i,k],bh[k],bl[k],ch[i],cl[i])
    return ch,cl


@jit(nopython=True, cache=True)
def _solve(ah,al,bh,bl):
    """The solution of a x = b, by Gauss-Jordan elimination with pivoting"""
    (ah,al,bh,bl) = (ah.copy(),al.copy(),bh.copy(),bl.copy())
    n,m = bh.shape
    for i in range(n):
        p = i+np.argmax(np.abs(ah[i:,i])) # the pivot
        if ah[p,i]==0.: # singular, the caller sees it is not finite
            return np.full((n,m),np.nan),np.full((n,m),np.nan)
        if p!=i:
            for x in (ah,al,bh,bl):
                for j in range(x.shape[1]): x[i,j],x[p,j] = x[p,j],x[i,j]
        # the inverse of the pivot, with one Newton step
        r = 1./ah[i,i]
        h,e = _mul(ah[i,i],al[i,i],r,0.)
        h,e = _add(1.,0.,-h,-e)
        h,e = _mul(h,e,r,0.)
        rh,rl = _add(r,0.,h,e)
        for (xh,xl) in ((ah,al),(bh,bl)):
            for j in range(xh.shape[1]):
                xh[i,j],xl[i,j] = _mul(xh[i,j],xl[i,j],rh,rl)
        for k in range(n):
            if k==i: continue
            fh,fl = -ah[k,i],-al[k,i]
            _add_row(fh,fl,ah[i,i:],al[i,i:],ah[k,i:],al[k,i:])
            _add_row(fh,fl,bh[i],bl[i],bh[k],bl[k])
    return bh,bl


def _full(x):
    """The real matrix [[Re,-Im],[Im,Re]] of a complex one"""
    n = x[0].shape[0]//2
    return [np.concatenate([m,np.concatenate([-m[n:],m[:n]])],axis=1) for m in x]


def surface_green(intra,inter,cou,energy,delta):
    """The surface Green's function g of a semi-infinite lead with onsite
    matrix intra and hopping inter, its selfenergy cou g cou^dag through the
    coupling cou, and the residual of the Dyson equation of g, see
    rg.surface_dyson_residual. Same steps and same stopping rule as
    rg.green_renormalization_python. The result is NaN where a matrix is
    singular. The selfenergy is rounded only at the end, since a flat band
    makes g large and cancels in the product."""
    from .rg import decimation_limits
    n = intra.shape[0]
    def split(m): # the pair (hi,lo) of [Re,Im]
        m = np.asarray(m,dtype=np.complex128)
        m = np.concatenate([m.real,m.imag])
        return m,np.zeros_like(m)
    def add(x,y): return _add(*x,*y)
    def sub(x,y): return _add(*x,-y[0],-y[1])
    def mul(x,y): return _matmul(*_full(x),*y)
    def both(x): return [(x[0][:,i*n:(i+1)*n].copy(),x[1][:,i*n:(i+1)*n].copy())
                         for i in range(2)]
    z = split((energy+1j*delta)*np.identity(n))
    a,b,bd = split(intra),split(inter),split(np.conj(inter).T)
    (eps,eps_s,alpha,beta) = (a,a,b,bd)
    _,nite,error = decimation_limits(delta)
    for ite in range(nite):
        rhs = [np.concatenate([beta[i],alpha[i]],axis=1) for i in range(2)]
        sol = _solve(*_full(sub(z,eps)),*rhs)
        # alpha and beta times the inverse of z-eps times [beta,alpha]
        (ab,aa),(bb,ba) = both(mul(alpha,sol)),both(mul(beta,sol))
        eps_s = add(eps_s,ab)
        eps = add(add(eps,ab),ba)
        alpha,beta = aa,bb
        # also stops at a NaN
        if not max(np.max(np.abs(alpha[0])),np.max(np.abs(beta[0])))>=error: break
    iden = split(np.identity(n))
    g = _solve(*_full(sub(z,eps_s)),*iden)
    m = sub(sub(z,a),mul(mul(b,g),bd))
    residual = np.max(np.abs(sub(mul(m,g),iden)[0]))
    selfe = mul(mul(split(cou),g),split(np.conj(cou).T))
    def join(x): return x[0][:len(x[0])//2] + 1j*x[0][len(x[0])//2:]
    return join(g),join(selfe),residual
