"""GUI launcher.

Running `python main.py` from this directory launches the Tkinter GUI.
The actual implementation lives in `ois_bootstrap.gui`; this file is a
thin shim, kept so `python main.py` works out-of-the-box.

Equivalent modern entry point:
    python -m ois_bootstrap --gui
"""

from ois_bootstrap.gui import main

if __name__ == "__main__":
    main()
