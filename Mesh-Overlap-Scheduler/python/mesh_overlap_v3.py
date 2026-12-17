"""Compatibility CLI; pre-alignment V3 is archived under legacy/."""
try:
    from .mesh_overlap import *
except ImportError:
    from mesh_overlap import *
if __name__ == "__main__":
    main()
