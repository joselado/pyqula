"""jax/GPU counterpart of chitk.rpadress: the RPA dressing of one chunk of
frequencies as one batched solve on the device, (1 - chi0 V) X = chi0.
Imported only when the package-wide switch is on."""

from .. import gpu # switches jax to double precision, before any array
import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def _solve(c,v):
    n = c.shape[-1]
    a = jnp.eye(n,dtype=c.dtype) - jnp.matmul(c,v)
    return jnp.linalg.solve(a,c)


def solve_chunk(c,v):
    """X = (1 - c v)^-1 c for a stack c of shape (m,n,n) and v one (n,n)
    matrix or a stack (m,n,n), computed on the device of the switch and
    returned to the host as a numpy array of the dtype of c"""
    dev = gpu.get_device()
    c = jax.device_put(c,dev)
    v = jax.device_put(v,dev)
    return np.asarray(_solve(c,v))
