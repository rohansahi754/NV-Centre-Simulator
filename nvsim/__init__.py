"""nvsim - Lindblad master-equation simulator for the NV- centre in diamond.

Seven-level model (3 ground-state spin levels, 3 excited-state spin levels,
1 metastable singlet), solved with QuTiP.  Units throughout:
    time         : microseconds (us)
    rates        : MHz  (= 1/us, NOT angular)
    frequencies  : MHz  (converted to angular 2*pi*MHz inside Hamiltonians)
    magnetic field: mT
"""
from .parameters import NVParameters
from .model import NVModel
from . import experiments, rate_equations

__all__ = ["NVParameters", "NVModel", "experiments", "rate_equations"]
__version__ = "0.1.0"
