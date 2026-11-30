"""The old name of the mean-field entry point, kept for the scripts that
call scftypes.selfconsistency and scftypes.guess. selfconsistency is
meanfield.Vinteraction, which refuses the keywords of the old interface
with a message naming the new ones. The old SCF object (scfclass) and its
update step (scftk/updatescf.py) had no caller and were removed."""

from .meanfield import guess # function to calculate guesses
from .meanfield import Vinteraction as selfconsistency
