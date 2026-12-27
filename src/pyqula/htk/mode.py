# library to verify the type of Hamiltonian
import numpy as np

def check_mode(h,n):
    # a Nambu Hamiltonian is always spinful in pyqula, so there is no
    # "spinless_nambu" mode: turn_nambu() makes a spinless Hamiltonian
    # spinful before doubling it
    if n=="spinful_nambu":
        if h.has_spin and h.has_eh: return True
        else: return False
    elif n=="spinful":
        if h.has_spin and (not h.has_eh): return True
        else: return False
    elif n=="spinless":
        if (not h.has_spin) and (not h.has_eh): return True
        else: return False
    else:
        raise ValueError("unknown mode '"+str(n)+"'; check_mode accepts "
                "'spinless', 'spinful' and 'spinful_nambu'")



def reduce_hamiltonian(self):
    """Try to reduce the dimensionality of the Hamiltonian"""
    # every branch returns a new Hamiltonian, so that the caller can mutate
    # the reduced one without reaching back into the one it was built from
    if self.check_mode("spinless"): return self.copy() # nothing to do
    elif self.check_mode("spinful"): # spinful Hamiltonian
        h = self.copy() # copy Hamiltonian
        h.remove_spin() # remove the spin degree of freedom
        h0 = h.copy() # copy Hamiltonian
        h.turn_spinful() # add spin degree of freedom
        if self.same_hamiltonian(h): 
#            print("Hamiltonian has become spinless")
            return h0 # return the spinless one
        else: return self.copy() # return the spinful one
    else: return self.copy() # nothing to do


def same_hamiltonian(self,h,ntries=10):
    """Whether two Hamiltonians are the same: their Bloch matrices at a few
    random k-points agree to 1e-6 of the largest hopping. The onsite terms
    enter only with their rounding, 1e-12 of the largest matrix element, so
    a small exchange or spin-orbit coupling next to a strong potential, or
    without any hopping, still makes a difference"""
    from ..multicell import _largest_entries
    if h.dimensionality==0: ntries = 1
    hk1 = self.get_hk_gen()
    hk2 = h.get_hk_gen()
    hop = max(_largest_entries(self)[0],_largest_entries(h)[0])
    for i in range(ntries):
      k = np.random.random(3)
      m1,m2 = hk1(k),hk2(k)
      largest = max(np.max(np.abs(m1)),np.max(np.abs(m2)))
      if np.max(np.abs(m1-m2))>1e-6*hop+1e-12*largest: return False
    return True


def turn_spinful(self,enforce_tr=False):
    """Turn the hamiltonian spinful"""
    if self.has_spin: return # already spinful
    if self.is_sparse: # sparse Hamiltonian, kept sparse (no N^2 copy)
      from ..increase_hilbert import spinful_sparse
      def fun(m):
          if enforce_tr: return spinful_sparse(m,m.conjugate())
          else: return spinful_sparse(m)
      self.modify_hamiltonian_matrices(fun) # modify the matrices
      self.has_spin = True # set spinful
      self.turn_sparse() # the sparse format of the package
    else: # dense Hamiltonian
      from ..increase_hilbert import spinful
      def fun(m):
          if enforce_tr: return spinful(m,np.conjugate(m))
          else: return spinful(m)
      self.modify_hamiltonian_matrices(fun) # modify the matrices
      self.has_spin = True # set spinful


def make_compatible(h1,h2):
    """Make a Hamiltonian h1 compatible with hamiltonian h2"""
    ho = h1.copy() # copy Hamiltonian
    if h2.has_spin: ho.turn_spinful() # make spinful
    if h2.has_eh: ho.turn_nambu() # add e-h symmetry
    return ho


