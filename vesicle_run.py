"""Stage measurement output, then publish it without discarding completed work."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil
import socket
import tempfile
import time
import uuid
from vesicle_artifacts import geometry_entries, is_system_metadata, relative_artifact_path

# Windows sync clients, previewers and scanners can briefly deny rename/delete.
# Permanent permission failures still stop the run after this bounded wait.
RETRY_DELAYS = (0.2, 0.5, 1.0, 2.0, 3.0)


def _retry_file_operation(operation):
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return operation()
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == len(RETRY_DELAYS):
                raise
            if attempt == 0:
                print("Windows temporarily blocked an output operation; retrying...", flush=True)
            time.sleep(RETRY_DELAYS[attempt])


def _relocate_value(value, source, destination):
    """Relocate path values after JSON decoding, including Windows backslashes."""
    source, destination = str(source), str(destination)
    if isinstance(value, str):
        if value == source or value.startswith((source + "/", source + "\\")):
            return destination + value[len(source):]
        return value
    if isinstance(value, list):
        return [_relocate_value(item, source, destination) for item in value]
    if isinstance(value, dict):
        return {key: _relocate_value(item, source, destination) for key, item in value.items()}
    return value


def _relocate_artifacts(directory, source, destination):
    # Exhaust directory iterators before attempting a Windows directory rename.
    for path in sorted(directory.rglob("*")):
        if is_system_metadata(path) or not path.is_file():
            continue
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            updated = _relocate_value(payload, source, destination)
            if updated != payload:
                path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        elif path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            updated = _relocate_value(rows, source, destination)
            if updated != rows:
                with path.open("w", newline="", encoding="utf-8") as handle:
                    csv.writer(handle).writerows(updated)


def _seal_manifest(directory, run_id, publication_status):
    manifest_path = directory / "current_measurements.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Seal only scientific artifacts, including when publishing an older draft.
    manifest["geometry_files"] = geometry_entries(manifest)
    for entry in manifest["files"] + manifest["geometry_files"]:
        artifact = directory / relative_artifact_path(entry["name"])
        if not artifact.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Output manifest contains an artifact outside the result folder")
        entry["sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest["run_id"] = run_id
    manifest["publication_status"] = publication_status
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _acquire_lock(lock, out, run_id):
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        owner = "Owner information is unavailable (possibly an older lock)."
        try:
            info = json.loads(lock.read_text(encoding="utf-8"))
            owner = f"Recorded owner: PID {info.get('pid')}, computer {info.get('host')}, started {info.get('started_utc')}."
        except (OSError, ValueError, AttributeError):
            pass
        raise RuntimeError(
            f"Output is locked: {lock}\n{owner}\n"
            "Check for an active measurement on this or another computer. Only after confirming "
            "none is running, rename the .lock file, or choose a new output folder outside cloud sync."
        ) from None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(run_id=run_id, pid=os.getpid(), host=socket.gethostname(),
                           started_utc=datetime.now(timezone.utc).isoformat(),
                           output_dir=str(out)), handle, indent=2)
    except BaseException:
        try:
            lock.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _release_lock(lock, run_id):
    try:
        if not lock.exists():
            return
        info = json.loads(lock.read_text(encoding="utf-8"))
        if info.get("run_id") != run_id:
            print(f"WARNING: Lock ownership changed; leaving {lock} untouched.", flush=True)
            return
        _retry_file_operation(lambda: lock.unlink(missing_ok=True))
    except (OSError, ValueError, AttributeError) as exc:
        print(f"WARNING: Could not release {lock}: {exc}. After confirming no run is active, "
              "rename this lock before reusing the output folder.", flush=True)


def publish_run(out_dir, operation, *, review=False):
    out = Path(out_dir).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.with_name(out.name + ".lock")
    run_id = uuid.uuid4().hex
    _acquire_lock(lock, out, run_id)
    stage = backup = None
    completed = False
    try:
        if review and out.exists():
            raise FileExistsError(f"Review destination already exists: {out}")
        stage = Path(tempfile.mkdtemp(prefix=".vr-" if review else out.name + ".pending-", dir=out.parent))
        operation(stage)
        completed = True
        try:
            if out.exists():
                for name in ("analysis_plan.json", "step6_plot_hierarchy.json"):
                    if (out / name).is_file() and not (stage / name).exists():
                        shutil.copy2(out / name, stage / name)
            _relocate_artifacts(stage, stage, out)
            manifest = _seal_manifest(stage, run_id, "published")
            # Read before committing; a provenance error must not replace old results.
            provenance = json.loads((stage / "measurement_provenance.json").read_text(encoding="utf-8"))
            if out.exists():
                if review:
                    raise FileExistsError(f"Review destination appeared during publication: {out}")
                candidate = out.with_name(out.name + ".previous-" + run_id[:12])
                _retry_file_operation(lambda: out.rename(candidate))
                backup = candidate
            try:
                _retry_file_operation(lambda: stage.rename(out))
            except BaseException:
                if backup is not None:
                    try:
                        if out.exists():
                            raise FileExistsError(f"Destination appeared during rollback: {out}")
                        _retry_file_operation(lambda: backup.rename(out))
                        backup = None
                    except OSError as rollback_error:
                        print(f"WARNING: Previous results could not be restored to {out}: {rollback_error}. "
                              f"They remain at {backup}.", flush=True)
                raise
        except BaseException as exc:
            # Never recursively delete completed work after a publication failure.
            try:
                manifest_path = stage / "current_measurements.json"
                pending = json.loads(manifest_path.read_text(encoding="utf-8"))
                pending["publication_status"] = "pending"
                manifest_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
                _relocate_artifacts(stage, out, stage)
                _seal_manifest(stage, run_id, "pending")
            except Exception as repair_error:
                print(f"WARNING: Staged references/hashes could not be finalized: {repair_error}. "
                      "Retained files require verification before reuse.", flush=True)
            win_code=getattr(exc,'winerror',None)
            code=f" [WinError {win_code}]" if win_code is not None else ""
            message = (f"Measurement finished, but results could not be published to {out}.\n"
                       f"{type(exc).__name__}{code}: {exc}\n"
                       f"Staged files were retained at {stage}.\n"
                       "Close programs previewing these folders, pause cloud sync, or rerun Step 4 "
                       "with a new output folder outside Dropbox/OneDrive. Do not combine partial results.")
            if backup is not None:
                message += f"\nPrevious results remain at {backup}."
            if isinstance(exc, Exception):
                raise RuntimeError(message) from exc
            print(message, flush=True)
            raise
        print(f"Published {manifest.get('run_status', 'complete')} run: {out}", flush=True)
        if backup is not None:
            print(f"Previous output preserved: {backup}", flush=True)
        return provenance
    finally:
        # Cleanup must neither mask the measurement error nor skip lock release.
        try:
            if stage is not None and not completed and stage.exists():
                try:
                    _retry_file_operation(lambda: shutil.rmtree(stage))
                except OSError as cleanup_error:
                    print(f"WARNING: Incomplete staged files remain at {stage}: {cleanup_error}. "
                          "Do not use them as completed measurements.", flush=True)
        finally:
            _release_lock(lock, run_id)
