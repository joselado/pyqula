import numpy as np


def selfconvolve(ds):
    """Do a selfconvolution"""
    if len(ds.shape)!=2:
        raise ValueError("selfconvolve expects a two-dimensional array, with "
                "the x and y columns")
    return selfconvolve_fft(ds)


def selfconvolve_fft(ds):
    """Convolve a 2D array with itself using periodic boundary conditions,
    out[q] = sum_k ds[k]*ds[k+q], computed exactly (up to float roundoff)
    via FFT instead of an O(nx^2*ny^2) double loop. By the Wiener-Khinchin
    theorem this autocorrelation equals
    real(ifft2(fft2(ds)*conj(fft2(ds)))); the usual
    convolution-vs-correlation direction-of-shift ambiguity of that
    identity doesn't matter here because out is always even in q
    (relabeling k'=k+q in the defining sum maps q -> -q back onto the same
    sum, so out[q]==out[-q] regardless of ds), so no extra index flip is
    needed."""
    F = np.fft.fft2(ds)
    return np.real(np.fft.ifft2(F*np.conj(F)))


from .temperaturetk.convolution import temperature_convolution
