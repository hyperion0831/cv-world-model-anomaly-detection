"""numba must be loaded before sapien: the other order breaks numba's compiler in the same process (both carry an LLVM), and the test
suite imports both (tests/env pulls in sapien, tests/real_world compiles with numba)."""
try:
    import numba

    @numba.njit
    def _warm(x):
        return [x, x]

    _warm(1.0)
except ImportError:
    pass
