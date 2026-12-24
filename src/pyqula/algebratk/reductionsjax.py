import jax.numpy as jnp

# Reductions of a jax array that a convergence or a bound test relies on.


def largest_modulus(x):
    """The largest |x_i| of a jax array, infinite when an entry is not
    finite, so that a comparison with a bound or a tolerance fails for it.
    jnp.max alone does not keep a NaN on jax's CPU backend: of 5000 ones and
    one NaN it gives 1, and of 5000 NaN it gives -inf"""
    a = jnp.abs(x)
    return jnp.where(jnp.all(jnp.isfinite(a)), jnp.max(a), jnp.inf)
