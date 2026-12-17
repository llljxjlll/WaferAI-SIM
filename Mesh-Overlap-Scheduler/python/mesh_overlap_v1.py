"""Compatibility CLI; current implementation is paper_scheduler."""
try:
    from .mesh_overlap import *
except ImportError:
    from mesh_overlap import *
if __name__ == "__main__":
    main()
