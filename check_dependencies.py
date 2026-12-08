#!/usr/bin/env python3
"""Verify the packages the v5 pipeline needs.

Usage:
    python check_dependencies.py
"""

import importlib
import sys

# scipy and scikit-image moved from "optional" to required in v5: the
# compartment geometry, the radial membrane profile and the single morphology
# backend all depend on them. v3 imported scipy without declaring it, and
# silently produced different shape numbers when scikit-image was missing.
REQUIRED = {
    "numpy": "numpy",
    "scipy": "scipy",
    "skimage": "scikit-image",
    "matplotlib": "matplotlib",
    "tifffile": "tifffile",
    "PIL": "Pillow",
}
GUI_ONLY = {
    "PyQt6": "PyQt6",
    "cv2": "opencv-python",
    "cellpose": "cellpose",
}
OPTIONAL = {
    "imageio": "imageio",
    # Cytation 5 naming system: reading and writing the Excel plate-map template.
    # Without it, paste the plate map into Step 1 or import it as a CSV instead.
    "openpyxl": "openpyxl",
}

print("=" * 66)
print("Quantitative Vesicle Analysis v7.0.6 - Dependency Check")
print("=" * 66)

missing_required, missing_gui, missing_optional = [], [], []


def check(group, label, sink):
    print(f"\n{label}")
    print("-" * 66)
    for module, package in group.items():
        try:
            importlib.import_module(module)
            print(f"OK   {package:26s} [INSTALLED]")
        except ImportError:
            print(f"MISS {package:26s} [NOT INSTALLED]")
            sink.append(package)


check(REQUIRED, "Required for all measurement and analysis scripts:", missing_required)
check(GUI_ONLY, "Required only for the GUI and segmentation:", missing_gui)
check(OPTIONAL, "Optional:", missing_optional)

exit_code = 0
print("\n" + "=" * 66)
if missing_required:
    print("\nMISSING REQUIRED PACKAGES")
    print("  pip install " + " ".join(missing_required))
    exit_code = 1
if missing_gui:
    print("\nGUI/segmentation packages missing (command-line scripts still work):")
    print("  pip install " + " ".join(missing_gui))
if missing_optional:
    print("\nOptional packages missing:")
    print("  pip install " + " ".join(missing_optional))
if not (missing_required or missing_gui or missing_optional):
    print("\nAll packages installed.")

print("\nSYSTEM INFORMATION")
print("-" * 66)
print(f"Python version: {sys.version.split()[0]}")
if sys.version_info < (3, 9):
    print("ERROR: Python 3.9 or higher is required")
    exit_code = 1
else:
    print("OK: Python version is compatible")

try:
    import torch

    print(f"\nPyTorch version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"OK: CUDA available - {torch.cuda.get_device_name(0)}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("OK: Apple Metal (MPS) available")
    else:
        print("-- No GPU acceleration detected; Cellpose will use the CPU")
except ImportError:
    print("\n-- PyTorch not installed - cannot check GPU status")

print("\n" + "=" * 66)
raise SystemExit(exit_code)
