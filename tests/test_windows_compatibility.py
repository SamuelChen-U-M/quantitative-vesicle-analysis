"""Cross-platform behaviour, with an emphasis on what breaks only on Windows.

These run on any platform: the point is to catch a Windows-only defect from a
Mac or Linux machine, before it reaches a lab PC.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import PurePosixPath, PureWindowsPath

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import preprocess_flatfield  # noqa: E402
import measure_vesicles  # noqa: E402

BATCH_FILES = (
    "setup_windows.bat",
    "launch_vesicle_analysis.bat",
    "launch_with_console.bat",
    "run_tests_windows.bat",
    "run_pipeline_windows.bat",
    "enable_gpu_windows.bat",
)


class BatchFileTests(unittest.TestCase):
    def test_batch_files_exist(self):
        for name in BATCH_FILES:
            self.assertTrue((ROOT / name).is_file(), f"missing {name}")

    def test_batch_files_use_crlf_and_ascii(self):
        # cmd.exe mis-parses LF-only batch files, and a non-ASCII byte in a batch
        # file is interpreted through whatever code page the console happens to
        # be using.
        for name in BATCH_FILES:
            data = (ROOT / name).read_bytes()
            self.assertNotIn(b"\n", data.replace(b"\r\n", b""), f"{name} has bare LF line endings")
            data.decode("ascii")  # raises if any byte is non-ASCII

    def test_batch_files_are_location_independent(self):
        # Without `cd /d "%~dp0"` a double-clicked shortcut runs in the wrong
        # directory; the quotes are what allow a path containing spaces.
        for name in BATCH_FILES:
            text = (ROOT / name).read_text(encoding="ascii")
            self.assertIn('cd /d "%~dp0"', text, f"{name} does not anchor to its own folder")

    def test_launchers_quote_the_interpreter_path(self):
        for name in BATCH_FILES:
            text = (ROOT / name).read_text(encoding="ascii")
            if ".venv" in text:
                self.assertIn('".venv\\Scripts\\', text,
                              f"{name} uses an unquoted interpreter path")

    def test_gui_launcher_uses_pythonw(self):
        text = (ROOT / "launch_vesicle_analysis.bat").read_text(encoding="ascii")
        self.assertIn("pythonw.exe", text)


class PathSafetyTests(unittest.TestCase):
    def test_session_names_never_contain_a_path_separator(self):
        # str() on a Windows relative path yields backslashes; if those reached
        # the session label they would end up inside a filename.
        for relative in (PureWindowsPath("cond A/640"), PurePosixPath("cond A/640"),
                         PureWindowsPath("a/b/c")):
            name = preprocess_flatfield.session_name(relative)
            self.assertNotIn("\\", name)
            self.assertNotIn("/", name)
            self.assertTrue(name)

    def test_session_name_survives_awkward_characters(self):
        name = preprocess_flatfield.session_name(PurePosixPath("Cond: 2 (rep #1)/640 nm"))
        self.assertNotIn(":", name)
        self.assertNotIn("#", name)
        self.assertNotIn(" ", name)

    def test_group_labels_avoid_windows_reserved_names(self):
        # CON, PRN, AUX, NUL, COM1-9 and LPT1-9 cannot be used as filenames on
        # Windows even with an extension.
        for reserved in ("CON", "PRN", "AUX", "NUL", "COM1", "LPT9"):
            self.assertNotEqual(
                measure_vesicles.safe_filename_component(reserved).upper(), reserved)

    def test_group_labels_strip_illegal_characters(self):
        for illegal in ('TRAP/CPP', 'a:b', 'a*b', 'a?b', 'a"b', "a<b", "a>b", "a|b"):
            cleaned = measure_vesicles.safe_filename_component(illegal)
            for character in '/\\:*?"<>|':
                self.assertNotIn(character, cleaned)

    def test_group_labels_do_not_end_in_a_dot_or_space(self):
        # Windows silently strips a trailing dot or space, which would make two
        # distinct conditions collide in one file.
        for awkward in ("Condition.", "Condition ", "Condition. "):
            cleaned = measure_vesicles.safe_filename_component(awkward)
            self.assertFalse(cleaned.endswith((".", " ")), cleaned)


class ConsoleEncodingTests(unittest.TestCase):
    def test_backend_scripts_print_only_ascii(self):
        # A Windows console defaults to a legacy code page, so a non-ASCII
        # character in a print() raises UnicodeEncodeError mid-run.
        for name in ("measure_vesicles.py", "compute_ratio_summary.py",
                     "preprocess_flatfield.py", "run_pipeline.py",
                     "check_dependencies.py", "vesicle_io.py", "vesicle_regions.py",
                     "vesicle_stats.py"):
            source = (ROOT / name).read_text(encoding="utf-8")
            try:
                source.encode("ascii")
            except UnicodeEncodeError as error:
                offending = source[error.start:error.end]
                self.fail(f"{name} contains non-ASCII {offending!r} at offset {error.start}")

    def test_gui_forces_utf8_for_children(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        self.assertIn('environment["PYTHONUTF8"] = "1"', source)
        self.assertIn('environment["PYTHONIOENCODING"] = "utf-8"', source)

    def test_gui_suppresses_child_console_windows_on_windows(self):
        source = (ROOT / "vesicle_analysis_gui.py").read_text(encoding="utf-8")
        self.assertIn("CREATE_NO_WINDOW", source)
        # Every subprocess launch must carry the flag, or a console flashes.
        self.assertEqual(source.count("subprocess_flags()"),
                         source.count("subprocess.Popen(") + source.count("subprocess.run(") + 1,
                         "a subprocess call site is missing **subprocess_flags()")


if __name__ == "__main__":
    unittest.main(verbosity=2)
