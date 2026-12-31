import math

from pyqula import parallelslurm


def test_batches_of_jobs_return_every_input():
    """Several inputs in one job give the same list as one input per job,
    also when the number of inputs is not a multiple of the batch"""
    out = parallelslurm.pcall(math.factorial, range(9), batch_size=3,
            backend="local", cores=2)
    assert out == [math.factorial(n) for n in range(9)]
