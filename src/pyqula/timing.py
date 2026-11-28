from __future__ import print_function,division
import time

printall = False
silent = False


class Testimator:
  def __init__(self,title="",maxiter=None,silent=silent):
    self.t0 = time.perf_counter() # starting time
    self.title = title
    self.maxiter = maxiter
    self.silent = silent
    self.i = 0
    if len(title)>0 and not silent: print(title)
  def remaining(self,i,tot):
    """Print the ramining time in this task"""
    t = time.perf_counter() # current time
    dt = t - self.t0 # difference in time
    out = self.title + " " # empty line
    for j in range(10):
      if j<(i/tot*10): out += "#"
      else: out += " "
    out += str(round(i/tot*100))+"% completed,"
    trem = dt/(i+1)*(tot-i) # remaining time
    out += " remaining time "+str(round(trem,1))+"s"
    out += ", total time "+str(round(dt,1))+"s"
    if not self.silent:
        if printall: print(out)
        else: print(out,end="\r")
  def iterate(self):
      if self.silent: return
      if self.maxiter is not None: # of it has been provided
        self.remaining(self.i,self.maxiter) # execute
        self.i += 1 # increase
