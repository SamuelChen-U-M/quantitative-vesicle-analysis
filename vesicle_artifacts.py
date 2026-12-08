"""Manifest paths and non-scientific operating-system sidecars.

Old publications sometimes sealed folder settings as geometry. Readers tolerate
only these known sidecars; all actual geometry and measurement seals still apply.
Filtering is in memory and never rewrites an existing publication or draft.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath


def relative_artifact_path(name):
    """Validate both path syntaxes, even when opening a Windows run on macOS."""
    if not isinstance(name, str) or not name:
        raise ValueError("Invalid geometry artifact path")
    windows = PureWindowsPath(name)
    relative = PurePosixPath(name.replace("\\", "/"))
    if windows.drive or windows.root or relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ValueError("Invalid geometry artifact path")
    return Path(*relative.parts)


def is_system_metadata(path):
    """Recognize specific Windows/macOS folder settings and AppleDouble sidecars."""
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return name in {"desktop.ini", "thumbs.db", ".ds_store"} or name.startswith("._")


def geometry_entries(manifest):
    """Return valid scientific artifact entries from a current-run manifest."""
    entries = []
    for entry in manifest.get("geometry_files", []):
        relative = relative_artifact_path(entry.get("name", ""))
        if not is_system_metadata(relative):
            entries.append(entry)
    return entries
