import numpy as np
from . import keywords
from . import algebra
from .chitk import pmrkky # poor man RKKY



def rkky(h,mode="pm",**kwargs):
    """Compute the RKKY interaction using different methodologies"""
    if mode=="pm": # poor man's methodology
        return pmrkky.explicit_rkky(h,**kwargs) # return explicitly the RKKY
    elif mode=="LR": # linear response theory
        from .chitk import magneticresponse
        return magneticresponse.rkky(h,**kwargs)
    else:
        raise ValueError("unknown RKKY mode; the accepted ones are 'pm' (poor "
                "man's) and 'LR' (linear response)")



@keywords.renamed_keywords(info='verbose')
def rkky_map(h0,n=2,mode="LR",verbose=False,fsuper=8,**kwargs):
    """RKKY coupling between a reference site, the first of the unit cell,
    and every site of the cells up to n away.

    Returns one row (x,y,z,J) per site, with (x,y,z) its position relative
    to the reference site. mode="LR" is the linear response of rkky_generator
    and mode="pm" the total energy of explicit_rkky, in a periodic supercell
    of fsuper*n cells per direction, and for a finite system in the system
    itself."""
    info = verbose # print the progress
    h = h0.copy() # copy Hamiltonian
    g0 = h.geometry.copy() # copy initial geometry
    if mode=="pm" and h.dimensionality==0: # the sites as they are
        def get_rkky(d,ii,jj):
            return h.get_rkky(ii=ii,jj=jj,mode="pm",**kwargs)
    elif mode=="pm":
        from .htk.supercell import uncut_supercell
        h = uncut_supercell(h,fsuper*n) # get the supercell Hamiltonian
        gs = h.geometry # geometry of the supercell
        lat = np.array([gs.a1,gs.a2,gs.a3])[0:gs.dimensionality]
        inv = np.linalg.pinv(lat) # to fractional coordinates
        def to_cell(r,ii):
            """Index of the site of the supercell that is a periodic image of
            the site ii of the unit cell at the position r. Several orbitals
            can share a position, so only the copies of ii are looked at"""
            copies = np.where(gs.supercell_primal_index==ii)[0]
            dr = gs.r[copies] - r
            dr = dr - np.round(dr@inv)@lat # up to a lattice vector
            return copies[np.argmin(np.sum(dr**2,axis=1))]
        def get_rkky(d,ii,jj): # site ii in the cell d, site jj in the origin
            dr = d[0]*g0.a1 + d[1]*g0.a2 + d[2]*g0.a3 # shift
            i = to_cell(gs.r[jj] + g0.r[ii] - g0.r[jj] + dr,ii)
            e = h.get_rkky(ii=i,jj=jj,mode="pm",**kwargs) # get the RKKY
            return e
    elif mode=="LR":
        from .chitk.magneticresponse import rkky_generator
        rkkgen = rkky_generator(h,**kwargs) # function to call 
        def get_rkky(d,ii,jj): # define routine
            e = rkkgen(R=d,ii=ii,jj=jj)
#            e = h.get_rkky(R=np.array(d),ii=ii,jj=jj,
#                             mode="LR",**kwargs) # get the RKKY
            if info: print(d,ii,jj,e)
            return e
    else:
        raise ValueError("unknown mode; rkky_map accepts 'pm' (poor man's) "
                "and 'LR' (linear response)")

    eout = [] # output RKKY
    rout = [] # output locations
    for d in g0.neighbor_directions(n): # loop over directions
        d = np.array(d)
        jj = 0
        for ii in range(len(g0.r)): # loop over indexes
                if ii==jj and np.max(np.abs(d))==0: continue # same site
                ri = g0.r[ii] # position
                rj = g0.r[jj] # position
                e = get_rkky(d,ii=ii,jj=jj)
                dr = d[0]*g0.a1 + d[1]*g0.a2 + d[2]*g0.a3
                eout.append(e) # store RKKY
                rout.append(dr+ri-rj) # store location   
    rout = np.array(rout) # convert to array
    eout = np.array(eout) # convert to array
    return np.array([rout[:,0],rout[:,1],rout[:,2],eout]).T # return all
