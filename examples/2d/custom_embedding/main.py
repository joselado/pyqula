# Add the root path of the pyqula library
import os ; import sys 
sys.path.append(os.path.dirname(os.path.realpath(__file__))+"/../../../src")





import numpy as np

def get_bulk_green_function(h0,energy=0.0,eta=1e-3):
  """Bulk Green's function, and the selfenergy of a cell embedded in the crystal"""
  from pyqula import geometry
  from pyqula import green
  g = geometry.honeycomb_lattice()
  h = g.get_hamiltonian()
  h.intra = np.matrix(h0.intra)
  h.tx = np.matrix(h0.tx)
  h.ty = np.matrix(h0.ty)
  h.txy = np.matrix(h0.txy)
  h.txmy = np.matrix(h0.txmy)
  h.is_multicell
  #gf,selfe = green.bloch_selfenergy(h,energy=energy,delta=eta,mode="full",nk=10)
#  gf,selfe = green.bloch_selfenergy(h,energy=energy,delta=eta,mode="renormalization")
  gf,selfe = green.bloch_selfenergy(h,energy=energy,delta=eta,mode="adaptive")
  return gf,selfe # Green's function and selfenergy of the embedded cell




if __name__=="__main__":
    class H(): pass # dummy class
    h = H() # dummy object
    # create the Hamiltonian for the honeycomb lattice
    # in the following atributes you can put the matrices
    # of your specific model
    t = np.array([[0.,1.],[0.,0.]])
    h.intra = t + t.T # intracell hopping
    h.tx = t # hopping in a1 direction
    h.ty = t # hopping in a2 direction
    h.txy = 0.*t # hopping in a1+a2 direction
    h.txmy = 0.*t # hopping in a1-a2 direction
    eta = 1e-2 # broadening
    import scipy.linalg as lg
    def f(e):
      gf,selfe = get_bulk_green_function(h,energy=e,eta=eta)
      ons = h.intra + np.diag([10000.0,0.]) # vacancy on the first site
#      ons = h.intra # pristine cell
      g = lg.inv((e+1j*eta)*np.identity(2) - ons - selfe)
      print(e)
      return -np.trace(g).imag
    es = np.linspace(-2.,2.,40)
    ds = [f(e) for e in es]
    np.savetxt("DOS.OUT",np.array([es,ds]).T)

    import matplotlib.pyplot as plt

    plt.plot(es,ds)
    plt.xlabel("Energy")
    plt.ylabel("DOS")
    plt.show()










