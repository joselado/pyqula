import numpy as np

from pyqula import geometry, ribbon, dos


def test_kpm_dos_on_the_bulk_of_a_spinless_ribbon():
    """The KPM DOS projected on the bulk rows of a spinless ribbon agrees
    with the one from the eigenstates, sum_n <n|P|n> times a Gaussian of
    the half width delta that the Jackson kernel gives. The bulk projector
    of a spinless Hamiltonian is a scipy dia_matrix, on which the projector
    check of the KPM DOS used to raise"""
    g = ribbon.bulk2ribbon(geometry.square_lattice(), n=4)
    h = g.get_hamiltonian(has_spin=False)
    h.add_onsite(lambda r: 0.3*np.cos(1.3*r[1]))  # inequivalent rows
    P = h.get_operator("bulk").get_matrix()
    p = np.real(P.diagonal())
    delta = 0.2
    es = np.linspace(-2., 2., 41)  # the Jackson width is uniform here
    sig = delta/np.sqrt(2.*np.log(2.))
    hk = h.get_hk_gen()
    ref, tot = 0., 0.
    ks = np.linspace(0., 1., 2000, endpoint=False)
    for k in ks:
        e, w = np.linalg.eigh(np.array(hk([k, 0., 0.])))
        gauss = np.exp(-(es[:, None] - e[None, :])**2/(2.*sig**2))
        ref = ref + gauss@np.sum(p[:, None]*np.abs(w)**2, axis=0)
        tot = tot + np.sum(gauss, axis=1)
    norm = len(ks)*np.sqrt(2.*np.pi)*sig
    ref, tot = ref/norm, tot/norm
    # the projection matters: the bulk rows are not an average row
    assert np.max(np.abs(ref - tot*np.sum(p)/len(p))) > 0.1*np.max(ref)
    hs = h.copy()
    hs.turn_sparse()
    y = dos.dos(hs, mode="KPM", energies=es, delta=delta, nk=400,
                random=False, operator="bulk", write=False)[1]
    assert np.max(np.abs(y - ref)) < 0.05*np.max(ref)
