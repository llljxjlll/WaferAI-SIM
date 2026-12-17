"""Current tuning entry: explicit offline --profile, no V3 self-calibration."""
try:
    from .mesh_overlap import *
except ImportError:
    from mesh_overlap import *
if __name__ == "__main__":
    main()
