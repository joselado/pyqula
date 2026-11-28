"""The old names of the mean-field keywords, which keep working as
deprecated aliases (see future_development/internal_consistency.md).

Every public mean-field loop of scftk is decorated with mean_field_names,
so an old name is mapped to the new one whichever loop it is passed to
first, and the loops below it only ever see the new names."""
from .. import keywords

mean_field_names = keywords.deprecated_keywords(
        constrains="constraints",
        maxite="maxiter",
        maxerror="tol",
        verbosity="verbose", # the same integer level
        )

# the anisotropic exchange of get_exchange_mean_field_hamiltonian, named
# J<shell><axis> as in get_combined_mean_field_hamiltonian (J1x, ...)
exchange_names = keywords.deprecated_keywords(**{
        "J"+a+s:"J"+s+a for a in "xyz" for s in "123"})

# a fixed chemical potential is fermi=, as in the conductivities, the
# anomalous Hall conductivity and the total energy. Only on the loops that
# take it as a number: generic_densitydensity_kpm has a fermi= of its own,
# the Fermi-level object its callers build
chemical_potential_names = keywords.deprecated_keywords(mu="fermi")
