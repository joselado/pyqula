
# redefine topological invariants

def get_berry_curvature(self,mode="Green",**kwargs):
    """Compute Berry curvature"""
    from ..topology import get_berry_curvature_master as BC
    return BC(self,mode=mode,**kwargs)
