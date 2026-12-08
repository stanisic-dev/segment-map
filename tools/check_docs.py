"""CI guard: rebuild the demo from the committed CSV and fail if docs/ is out of date."""

import sys

from segmap.cli import main

if __name__ == "__main__":
    sys.exit(main(["demo", "--check", *sys.argv[1:]]))
