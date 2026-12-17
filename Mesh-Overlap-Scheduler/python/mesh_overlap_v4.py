"""Compatibility CLI for the unified paper searcher."""
try:
    from .mesh_overlap import *
except ImportError:
    from mesh_overlap import *
if __name__ == "__main__":
    main()
