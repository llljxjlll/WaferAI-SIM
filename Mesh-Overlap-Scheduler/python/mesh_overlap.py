"""Current entry point: WiGHT paper §4 search (historical code in legacy/)."""
try:
    from .paper_scheduler import *
    from .paper_scheduler import main
except ImportError:
    from paper_scheduler import *
    from paper_scheduler import main

if __name__ == "__main__":
    main()
