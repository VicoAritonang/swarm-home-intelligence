"""Code shared *identically* between HomeSwarm-Sim and the real runtime (docs/07 §2).

Everything here is either pure Python (CRDT, placement, schemas, shield audit) or
array-namespace agnostic (``xp`` is ``numpy`` on peers, ``jax.numpy`` in the simulator),
so that observation building and action masking cannot drift between sim and real.
"""
