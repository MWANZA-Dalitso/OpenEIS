"""Entry point used by PyInstaller."""
import sys

from openeis.desktop.main import run

if __name__ == "__main__":
    sys.exit(run())
