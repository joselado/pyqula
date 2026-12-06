densedimension = 10000 # maximum allowed dimension for dense matrices

# Energies closer than this, relative to max(1,|E|), are one level. The
# rounding of a diagonalization splits a level degenerate by symmetry by
# about 1e-14, so densitymatrix.group_degenerate_levels gives such levels
# one occupation. By Weyl's inequality, dropping entries of H of norm below
# it moves no level by more than it, so it is also the largest spin-flip
# block that collinear=True of the mean field accepts
# (htk.eigenvectors.require_spin_blocks)
degeneracy_tolerance = 1e-12
