"""`python -m openeis` opens the graphical interface in the browser."""
import subprocess
import sys
from pathlib import Path


def main():
    app = Path(__file__).with_name("app.py")
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)] + sys.argv[1:]))


if __name__ == "__main__":
    main()
