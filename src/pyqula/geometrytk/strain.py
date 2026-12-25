def add_strain(g,s):
    """Add strain to a geometry"""
    if g.dimensionality!=2: # only for 2D
        raise ValueError("strain of a geometry is only implemented in 2d")
    g.get_fractional() # of the sites before the strain
    g.a1 = g.a1*(1.+s)
    g.a2 = g.a2*(1.-s)
    g.update_reciprocal() # b1,b2,b3 follow a1 and a2
    g.fractional2real()
