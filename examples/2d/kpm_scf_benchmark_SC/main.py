# Add the root path of the pyqula library
import os ; import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")

# Benchmark: exact-diagonalization SCF (get_mean_field_hamiltonian) versus
# the KPM/sparse SCF (get_mean_field_hamiltonian_kpm) for BdG/Nambu
# (superconducting) mean-field Hamiltonians, mirroring
# examples/readme_examples/scf_SC (onsite attractive U, singlet swave) and
# examples/readme_examples/scf_SC_triplet (attractive V1 + ferromagnetism,
# unconventional/triplet pairing).
#
# For BdG Hamiltonians (h.has_eh), get_dm_kpm (kpmtk/densitymatrix_kpm.py)
# tracks the required elements through the Nambu reordering
# (needed_entries of scftk/sparsemeanfield.py: which entries get_mf's
# electron/anomalous-sector extraction and get_dc_energy actually read, mapped into h.intra's native
# per-site-interleaved index convention -- see sctk/reorder.py), so it
# only evaluates those, not the whole dense block. Note dilute fillings
# (the swave case below uses filling=0.05) put the Fermi level very close
# to the band edge, needing a much larger npol than the non-SC benchmarks
# to resolve the gap accurately -- a standard KPM/Chebyshev resolution
# effect, not specific to has_eh. The npol=1500 of the swave case and the
# looser KPM tolerance of the triplet case were chosen when the KPM loop
# cycled at a floor falling as 1/npol, which turned out to be the Fermi
# level pinned to the KPM energy grid (future_development/bug_audit_5.md);
# with that fixed, both cases converge at tol=1e-4 with npol=600 and
# npol=400, the gaps then about 9e-4 and 1.2e-2 from the exact ones.
# With the settings below the exact gap of the swave case is 0.13002 and
# the one of the triplet case 0.14784.
#
# The two engines are compared at a fixed chemical potential, fermi=.
# At a filling the exact engine holds the charge of the paired state.
# The KPM loop uses the Fermi level of the normal state, so at a filling
# it misses the charge of a paired state and raises an error.
# The chemical potential of each case comes from an exact loop at the
# filling of the case.
import time
import numpy as np
from pyqula import geometry, meanfield

common = dict(tol=1e-4, mix=0.5, maxiter=150, verbose=0,
              return_total_energy=True)


def chemical_potential(build_h, filling, nk=8, seed=None, **kwargs):
    """The chemical potential of an exact loop at this filling. On this
    coarse mesh the triplet case does not hold its charge, so we take the
    last iteration of its loop"""
    if seed is not None: np.random.seed(seed)
    scf = meanfield.VJinteraction(build_h(), filling=filling, nk=nk,
            tol=1e-4, mix=0.5, maxiter=150, check_convergence=False,
            **kwargs)
    return scf.hamiltonian.fermi


def run_case(label, build_h, fermi, nk=8, npol=600, seed=None,
             kpm_maxerror=None, **kwargs):
    if seed is not None: np.random.seed(seed)
    h_ed = build_h()
    t0 = time.time()
    hed, eed = h_ed.get_mean_field_hamiltonian(nk=nk, fermi=fermi,
            **common, **kwargs)
    t_ed = time.time()-t0

    if seed is not None: np.random.seed(seed)
    h_kpm = build_h()
    t0 = time.time()
    kpm = dict(common)
    if kpm_maxerror is not None: kpm["tol"] = kpm_maxerror
    hkpm, ekpm = h_kpm.get_mean_field_hamiltonian_kpm(nk=nk, npol=npol,
            fermi=fermi, **kpm, **kwargs)
    t_kpm = time.time()-t0

    print(f"[2d-SC:{label}] ED  gap={hed.get_gap(): .6f}  energy={eed: .6f}  time={t_ed:6.2f}s")
    print(f"[2d-SC:{label}] KPM gap={hkpm.get_gap(): .6f}  energy={ekpm: .6f}  time={t_kpm:6.2f}s")
    print(f"[2d-SC:{label}] |delta gap|={abs(hed.get_gap()-hkpm.get_gap()):.2e}  "
          f"|delta E|={abs(eed-ekpm):.2e}")
    return hed, hkpm


def triangular_swave():
    h = geometry.triangular_lattice().get_hamiltonian()
    h.turn_nambu()
    return h


def triangular_triplet():
    h = geometry.triangular_lattice().get_hamiltonian()
    h.add_exchange([0., 0., 1.])
    h.setup_nambu_spinor()
    return h


# Case 1: onsite attractive Hubbard U, conventional (swave) singlet
# pairing, dilute filling -- as in examples/readme_examples/scf_SC
mu_u = chemical_potential(triangular_swave, 0.05, U=-1.0, mf="swave")
print(f"[2d-SC:U-swave] chemical potential {mu_u:.6f}")
hed_u, hkpm_u = run_case("U-swave", triangular_swave, mu_u, U=-1.0,
        mf="swave", npol=1500)

# Case 2: attractive first-neighbor V1 with a ferromagnetic exchange field,
# unconventional (odd-parity/triplet) pairing -- as in
# examples/readme_examples/scf_SC_triplet. The d-vector non-unitarity
# (get_dvector_non_unitarity) is a triplet-specific diagnostic beyond the
# gap/energy: it is nonzero only for a genuinely non-unitary triplet
# state, so matching it confirms the KPM path reproduces the unconventional
# character of the state, not just its overall energy scale.
mu_t = chemical_potential(triangular_triplet, 0.3, V1=-1.0, mf="random",
        seed=2)
print(f"[2d-SC:V1-triplet] chemical potential {mu_t:.6f}")
hed_t, hkpm_t = run_case("V1-triplet", triangular_triplet, mu_t, V1=-1.0,
        mf="random", npol=1000, seed=2, kpm_maxerror=2e-3)
d_ed = hed_t.get_dvector_non_unitarity()
d_kpm = hkpm_t.get_dvector_non_unitarity()
print(f"[2d-SC:V1-triplet] ED  <|d-vector non-unitarity|>={np.mean(np.abs(d_ed)):.4e}")
print(f"[2d-SC:V1-triplet] KPM <|d-vector non-unitarity|>={np.mean(np.abs(d_kpm)):.4e}")

import matplotlib.pyplot as plt

(k1,e1) = hed_u.get_bands() ; (k2,e2) = hkpm_u.get_bands()
plt.subplot(1,2,1)
plt.scatter(k1,e1,label="ED")
plt.scatter(k2,e2,label="KPM")
plt.legend()
plt.title("U-swave")
plt.xlabel("k-path") ; plt.ylabel("Energy")

(k3,e3) = hed_t.get_bands() ; (k4,e4) = hkpm_t.get_bands()
plt.subplot(1,2,2)
plt.scatter(k3,e3,label="ED")
plt.scatter(k4,e4,label="KPM")
plt.legend()
plt.title("V1-triplet")
plt.xlabel("k-path") ; plt.ylabel("Energy")
plt.show()
