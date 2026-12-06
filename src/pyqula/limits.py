densedimension = 10000 # maximum allowed dimension for dense matrices

# Energies closer than this, relative to max(1,|E|), are one level. The
# rounding of a diagonalization splits a level degenerate by symmetry by
# about 1e-14, so densitymatrix.group_degenerate_levels gives such levels
# one occupation. By Weyl's inequality, dropping entries of H of norm below
# it moves no level by more than it, so it is also the largest spin-flip
# block that collinear=True of the mean field accepts
# (htk.eigenvectors.require_spin_blocks)
degeneracy_tolerance = 1e-12

# Dimension of H(k) from which the exact spinful mean-field loop
# (scftk.spinspin, integration="ed") keeps the interaction, the density
# matrix and the mean field as sparse matrices on the coupled pairs
# (scftk.sparsemeanfield) instead of dense n x n ones. The diagonalization
# stays dense either way. It is the measured crossover of the cost of one
# iteration, on honeycomb islands and supercells with U, V1 and J1: at 196
# states the sparse storage was 0.8 to 1.0 times as fast as the dense
# one, at 256 states 1.0 to 1.5 times, and the gain grows from there on
# (future_development/mean_field_survey.md)
sparse_mean_field_dimension = 256
