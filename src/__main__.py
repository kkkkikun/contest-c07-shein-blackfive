"""python -m src <command> — entry point for the O3 pipeline."""
import sys

from .emit import main

if __name__ == "__main__":
    sys.exit(main())
