"""The old names of the mean-field keywords, which are refused with a
TypeError naming the new one (see future_development/internal_consistency.md).
They were deprecated aliases until 28 November 2026.

Every public mean-field loop of scftk is decorated with mean_field_names,
so an old name is refused whichever loop it is passed to first, instead of
being swallowed by the **kwargs of the loops below it."""
from .. import keywords

mean_field_names = keywords.renamed_keywords(
        constrains="constraints",
        maxite="maxiter",
        maxerror="tol",
        verbosity="verbose", # the same integer level
        )

# the anisotropic exchange of get_exchange_mean_field_hamiltonian, named
# J<shell><axis> as in get_combined_mean_field_hamiltonian (J1x, ...)
exchange_names = keywords.renamed_keywords(**{
        "J"+a+s:"J"+s+a for a in "xyz" for s in "123"})

# a fixed chemical potential is fermi=, as in the conductivities, the
# anomalous Hall conductivity and the total energy. Only on the loops that
# take it as a number: generic_densitydensity_kpm has a fermi= of its own,
# the Fermi-level object its callers build
chemical_potential_names = keywords.renamed_keywords(mu="fermi")
