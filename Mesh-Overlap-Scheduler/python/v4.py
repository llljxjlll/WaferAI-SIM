"""WiGHT paper search: partition pruning + overlap interval pruning."""
try:
    from .mesh_overlap import *
except ImportError:
    from mesh_overlap import *
if __name__ == "__main__":
    main()
