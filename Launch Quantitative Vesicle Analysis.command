#!/bin/bash
# Quantitative Vesicle Analysis: double-click in Finder to launch this folder.
# Compatible with macOS's bundled Bash 3.2. Does not install or update packages.

pause_on_error() {
    if [ -t 0 ]; then
        printf '\nPress Return to close this launcher... '
        IFS= read -r qva_reply
    fi
}

cd -- "$(dirname "$0")" || { pause_on_error; exit 1; }
qva_dir="$PWD"
if [ ! -f "$qva_dir/vesicle_analysis_gui.py" ]; then
    printf 'The launcher must stay beside vesicle_analysis_gui.py.\n'
    pause_on_error
    exit 1
fi

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

# An explicit choice takes precedence and must not silently fall back elsewhere.
# The optional text file contains one absolute interpreter path, without quotes.
qva_requested="${QVA_PYTHON:-}"
if [ -z "$qva_requested" ] && [ -f "$qva_dir/mac_python_path.txt" ]; then
    IFS= read -r qva_requested < "$qva_dir/mac_python_path.txt"
    qva_requested="${qva_requested%$'\r'}"
    if [ -z "$qva_requested" ]; then
        printf 'mac_python_path.txt is empty. Enter an absolute Python path or remove this optional file.\n'
        pause_on_error
        exit 1
    fi
fi

qva_probe='import sys
if sys.version_info < (3, 10):
    raise SystemExit("This release needs Python 3.10 or newer.")
import PyQt6.QtWidgets, numpy, scipy.ndimage, skimage.measure, matplotlib, tifffile, PIL, cv2
'

qva_python=""
if [ -n "$qva_requested" ]; then
    if [ ! -x "$qva_requested" ]; then
        printf 'The selected Python is not executable:\n  %s\n' "$qva_requested"
        printf 'Correct QVA_PYTHON or mac_python_path.txt.\n'
        pause_on_error
        exit 1
    fi
    if ! "$qva_requested" -c "$qva_probe"; then
        printf '\nThe selected Python could not load the GUI dependencies.\n'
        printf 'To install them into this environment, run:\n  %q -m pip install -r %q\n' "$qva_requested" "$qva_dir/requirements.txt"
        pause_on_error
        exit 1
    fi
    qva_python="$qva_requested"
else
    qva_candidates=("$qva_dir/.venv/bin/python3" "$qva_dir/.venv/bin/python")
    if [ -n "${CONDA_PREFIX:-}" ]; then
        qva_candidates+=("$CONDA_PREFIX/bin/python3" "$CONDA_PREFIX/bin/python")
    fi
    for qva_prefix in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" \
                      "$HOME/mambaforge" "$HOME/opt/miniconda3" "$HOME/opt/anaconda3"; do
        qva_candidates+=("$qva_prefix/bin/python3.12" "$qva_prefix/bin/python3" "$qva_prefix/bin/python")
    done
    qva_candidates+=("/opt/homebrew/bin/python3" "/usr/local/bin/python3")
    qva_on_path="$(command -v python3 2>/dev/null)"
    if [ -n "$qva_on_path" ]; then
        qva_candidates+=("$qva_on_path")
    fi
    for qva_candidate in "${qva_candidates[@]}"; do
        if [ -x "$qva_candidate" ]; then
            printf 'Checking Python: %s\n' "$qva_candidate"
            if "$qva_candidate" -c "$qva_probe"; then
                qva_python="$qva_candidate"
                break
            fi
        fi
    done
fi

if [ -z "$qva_python" ]; then
    printf '\nNo Python environment with the GUI dependencies was found.\n'
    printf 'If you already use QVA, put the full path to that Python executable\n'
    printf 'on the first line of mac_python_path.txt beside this launcher (no quotes).\n'
    printf '\nFor a fresh installation with Python 3.10 or newer, run:\n'
    printf '  cd %q\n' "$qva_dir"
    printf '  python3 -m venv .venv\n'
    printf '  .venv/bin/python -m pip install -r requirements.txt\n'
    printf '\nThen double-click this launcher again.\n'
    pause_on_error
    exit 1
fi

printf '\nStarting Quantitative Vesicle Analysis\nFolder: %s\nPython: %s\n\n' "$qva_dir" "$qva_python"
"$qva_python" "$qva_dir/vesicle_analysis_gui.py"
qva_status=$?
if [ "$qva_status" -ne 0 ]; then
    printf '\nThe application stopped with exit code %s. The error is shown above.\n' "$qva_status"
    pause_on_error
fi
exit "$qva_status"
