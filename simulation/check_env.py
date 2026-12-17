"""check_env.py -- prints the versions of the libraries this package uses. SPYDER: press F5."""
import sys
print("Python      ", sys.version.split()[0])
for name in ("numpy", "pandas", "sklearn", "matplotlib", "requests"):
    try:
        mod = __import__(name)
        print(f"{name:12s}", mod.__version__)
    except ImportError:
        print(f"{name:12s}", "NOT INSTALLED")
