"""Resume an offline teacher from a local or rclone-backed run directory."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .fettuccine_data import write_json


def stage_immutable_file(src: Path, dst: Path) -> None:
    """Create an O(1) hardlink snapshot of an atomic-replace artifact, falling back to copy across devices."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_immutable_tree(src_dir: Path, dst_dir: Path) -> None:
    """Recursively hardlink an artifact subdirectory (e.g. decodes/ or backbone/) into a snapshot directory."""
    if not src_dir.is_dir():
        return
    for root, _, filenames in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            if fname.endswith(".tmp"):
                continue
            stage_immutable_file(Path(root) / fname, target_root / fname)


def md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generation(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return len(state["history"]) - 1


def run_id(info):
    settings = {k: v for k, v in info.items() if k != "versions"}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


class DriveCheckpoints:
    """LAST is the commit point. It contains raw/EMA, optimizer, history and the full best snapshot."""

    def __init__(self, dest, binary):
        self.dest = dest.rstrip("/")
        self.binary = binary
        self._remote_verified = False

    def remote(self, name):
        return f"{self.dest}/{name}"

    def command(self, *args, missing_ok=False):
        result = subprocess.run([self.binary, *args, "--retries", "3"], capture_output=True,
                                text=True, timeout=1800)
        if missing_ok and result.returncode in (3, 4):
            return None
        if result.returncode:
            raise RuntimeError(f"rclone {args[0]} failed: {result.stderr.strip()}")
        return result.stdout

    def remote_json(self, name):
        data = self.command("cat", self.remote(name), missing_ok=True)
        return json.loads(data) if data else None

    def remote_progress(self, staged):
        """A stale/missing marker after preemption requires reading the actual remote LAST."""
        stat = self.command("lsjson", self.remote("LAST.pt"), "--stat", "--hash", "--hash-type",
                            "MD5", missing_ok=True)
        if stat is None:
            return None
        hashes = json.loads(stat).get("Hashes", {})
        digest = hashes.get("md5") or hashes.get("MD5")
        try:
            meta = self.remote_json("sync_meta.json") or {}
        except json.JSONDecodeError:
            meta = {}
        if digest and isinstance(meta, dict) and meta.get("last_md5") == digest and isinstance(meta.get("epoch"), int):
            return meta["epoch"], digest
        self.command("copyto", self.remote("LAST.pt"), str(staged), "--checksum")
        return generation(staged), md5(staged)

    def restore(self, out, *, resume, check_info):
        info = self.remote_json("run.json")
        with TemporaryDirectory(dir=out, prefix=".drive-") as scratch:
            stage = Path(scratch)
            staged = stage / "LAST.pt"
            progress = self.remote_progress(staged)
            if progress is None:
                files = self.command("lsf", self.dest, "--files-only", missing_ok=True) or ""
                if {"BEST.pt", "sync_meta.json", "log.jsonl"} & set(files.splitlines()):
                    raise ValueError("Drive run has recorded progress but no resumable LAST.pt")
            if info is None and progress is None:
                return
            if not resume:
                raise ValueError("Drive destination contains a run. Use --resume or a new destination.")
            if info is None:
                raise ValueError("Drive LAST.pt has no matching run.json")
            check_info(info)
            if not (out / "backbone").is_dir():
                self.command("copy", self.remote("backbone"), str(stage / "backbone"), "--checksum")
                (stage / "backbone").replace(out / "backbone")
            if not (out / "run.json").exists():
                write_json(out / "run.json", info)
            if progress is None:
                self._remote_verified = True
                return
            last = out / "LAST.pt"
            local_epoch = generation(last) if last.exists() else -1
            if local_epoch > progress[0]:
                self._remote_verified = True
                return
            if local_epoch == progress[0] and md5(last) == progress[1]:
                self._remote_verified = True
                return
            if not staged.exists():
                self.command("copyto", self.remote("LAST.pt"), str(staged), "--checksum")
            if md5(staged) != progress[1] or generation(staged) != progress[0]:
                raise RuntimeError("Drive LAST.pt changed during restore. Retry --resume.")
            staged.replace(last)
            self._remote_verified = True

    def publish_setup(self, out):
        # The run descriptor is only visible after its frozen backbone/tokenizer are complete.
        self.command("copy", str(out / "backbone"), self.remote("backbone"), "--checksum")
        self.command("copyto", str(out / "run.json"), self.remote("run.json"), "--checksum")

    def publish(self, out, history, best, *, publish_best, verify_remote: bool | None = None,
                meta_out: Path | None = None):
        epoch = history[-1]["epoch"]
        last = out / "LAST.pt"
        digest = md5(last)
        do_verify = (not self._remote_verified) if verify_remote is None else bool(verify_remote)
        if do_verify:
            with TemporaryDirectory(dir=out, prefix=".drive-") as scratch:
                current = self.remote_progress(Path(scratch) / "LAST.pt")
            if current and (current[0] > epoch or (current[0] == epoch and current[1] != digest)):
                raise RuntimeError("Drive has newer or divergent weights. Retry --resume.")
            self._remote_verified = True
        self.command("copyto", str(last), self.remote("LAST.pt"), "--checksum")
        if publish_best and best:
            self.command("copyto", str(out / "BEST.pt"), self.remote("BEST.pt"), "--checksum")
            self.command("copy", str(out / "decodes"), self.remote("decodes"), "--checksum")
        self.command("copyto", str(out / "log.jsonl"), self.remote("log.jsonl"), "--checksum")
        info = json.loads((out / "run.json").read_text())
        info.setdefault("dataset", "brandman_2024_text")
        info.setdefault("in_channels", 512)
        meta = dict(epoch=epoch, global_step=sum(row["steps"] for row in history),
                    best_val_wer=best["wer"] if best else None, last_md5=digest,
                    run_id=run_id(info),
                    updated_at_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "sync_meta.json", meta)
        if meta_out is not None and meta_out != out:
            stage_immutable_file(out / "sync_meta.json", meta_out / "sync_meta.json")
        self.command("copyto", str(out / "sync_meta.json"), self.remote("sync_meta.json"), "--checksum")


class AsyncDriveSyncer:
    """Non-blocking background Drive syncer for offline Teacher runs using O(1) hardlink snapshots."""

    _SNAPSHOT_FILES = ("run.json", "LAST.pt", "log.jsonl")

    def __init__(
        self,
        drive: DriveCheckpoints | str,
        rclone_bin: str = "rclone",
        *,
        retry_delays: tuple[float, ...] = (10.0,),
    ):
        self.drive = drive if isinstance(drive, DriveCheckpoints) else DriveCheckpoints(str(drive), rclone_bin)
        self.retry_delays = tuple(float(d) for d in retry_delays)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: dict | None = None
        self._in_flight = False
        self._closed = False
        self._seq = 0
        self._retry_best = False
        self._last_succeeded = False
        self._verified_once = False
        self._fatal_error: BaseException | None = None
        self._worker = threading.Thread(target=self._loop, name="teacher-rclone-sync", daemon=True)
        self._worker.start()

    @property
    def verified_once(self) -> bool:
        with self._lock:
            return self._verified_once

    def raise_if_fatal(self) -> None:
        with self._lock:
            err = self._fatal_error
        if err is not None:
            raise err

    def submit(
        self,
        out: Path,
        history: list[dict],
        best: dict | None,
        *,
        publish_best: bool = False,
        include_summary: bool = False,
    ) -> None:
        self.raise_if_fatal()
        out = Path(out)
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncDriveSyncer is already closed")
            self._seq += 1
            seq = self._seq
            eff_best = bool((publish_best or self._retry_best) and best is not None)
            self._retry_best = False

        snap_dir = out / f".rclone_snap_{seq}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir, ignore_errors=True)
        snap_dir.mkdir(parents=True, exist_ok=True)
        for fname in self._SNAPSHOT_FILES:
            src = out / fname
            if src.is_file():
                stage_immutable_file(src, snap_dir / fname)
        if include_summary and (out / "summary.json").is_file():
            stage_immutable_file(out / "summary.json", snap_dir / "summary.json")
        if eff_best:
            if (out / "BEST.pt").is_file():
                stage_immutable_file(out / "BEST.pt", snap_dir / "BEST.pt")
            if (out / "decodes").is_dir():
                stage_immutable_tree(out / "decodes", snap_dir / "decodes")

        history_lite = [dict(epoch=int(row["epoch"]), steps=int(row["steps"])) for row in history]
        best_lite = dict(wer=float(best["wer"])) if best is not None else None

        to_clean: list[Path] = []
        with self._cv:
            if self._pending is not None:
                prev = self._pending
                if prev["publish_best"] and not eff_best:
                    eff_best = True
                    if best_lite is None:
                        best_lite = prev["best"]
                    if (prev["snap_dir"] / "BEST.pt").is_file():
                        stage_immutable_file(prev["snap_dir"] / "BEST.pt", snap_dir / "BEST.pt")
                    if (prev["snap_dir"] / "decodes").is_dir():
                        stage_immutable_tree(prev["snap_dir"] / "decodes", snap_dir / "decodes")
                if prev["include_summary"] and not include_summary:
                    include_summary = True
                    if (prev["snap_dir"] / "summary.json").is_file():
                        stage_immutable_file(prev["snap_dir"] / "summary.json", snap_dir / "summary.json")
                to_clean.append(prev["snap_dir"])
            self._pending = dict(
                snap_dir=snap_dir,
                meta_out=out,
                history=history_lite,
                best=best_lite,
                publish_best=eff_best,
                include_summary=include_summary,
            )
            self._cv.notify_all()
        for stale_dir in to_clean:
            shutil.rmtree(stale_dir, ignore_errors=True)

    @staticmethod
    def _is_transient_rclone_error(exc: BaseException) -> bool:
        if isinstance(exc, subprocess.TimeoutExpired):
            return True
        return isinstance(exc, RuntimeError) and str(exc).startswith("rclone ")

    def _loop(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._closed and self._fatal_error is None:
                    self._cv.wait()
                if self._fatal_error is not None or (self._pending is None and self._closed):
                    if self._pending is not None:
                        shutil.rmtree(self._pending["snap_dir"], ignore_errors=True)
                        self._pending = None
                    return
                job = self._pending
                self._pending = None
                self._in_flight = True

            snap_dir: Path = job["snap_dir"]
            epoch = job["history"][-1]["epoch"] if job["history"] else -1
            try:
                ok = False
                for attempt in range(len(self.retry_delays) + 1):
                    try:
                        self.drive.publish(
                            snap_dir,
                            job["history"],
                            job["best"],
                            publish_best=job["publish_best"],
                            meta_out=job["meta_out"],
                        )
                        if job["include_summary"] and (snap_dir / "summary.json").is_file():
                            self.drive.command(
                                "copyto", str(snap_dir / "summary.json"), self.drive.remote("summary.json"), "--checksum"
                            )
                        ok = True
                        break
                    except BaseException as exc:
                        if not self._is_transient_rclone_error(exc):
                            raise
                        if attempt < len(self.retry_delays):
                            delay = self.retry_delays[attempt]
                            print(
                                f"WARNING: async Drive publish failed at epoch {epoch} ({exc}); retrying in {delay}s",
                                flush=True,
                            )
                            if delay > 0:
                                time.sleep(delay)
                            continue
                        print(
                            f"WARNING: transient async Drive publish failed at epoch {epoch} ({exc}); continuing training",
                            flush=True,
                        )
                with self._cv:
                    self._last_succeeded = ok
                    if ok:
                        self._verified_once = True
                    elif job["publish_best"]:
                        self._retry_best = True
            except BaseException as exc:
                with self._cv:
                    self._fatal_error = exc
                    self._last_succeeded = False
            finally:
                shutil.rmtree(snap_dir, ignore_errors=True)
                with self._cv:
                    self._in_flight = False
                    self._cv.notify_all()

    def flush(self) -> bool:
        with self._cv:
            while (self._pending is not None or self._in_flight) and self._fatal_error is None:
                self._cv.wait()
            err = self._fatal_error
            ok = self._last_succeeded
        if err is not None:
            raise err
        return ok

    def close(self) -> bool:
        try:
            ok = self.flush()
        finally:
            self.shutdown_no_throw()
        return ok

    def shutdown_no_throw(self) -> None:
        stale_dir = None
        with self._cv:
            self._closed = True
            if self._pending is not None:
                stale_dir = self._pending["snap_dir"]
                self._pending = None
            self._cv.notify_all()
        if stale_dir is not None:
            shutil.rmtree(stale_dir, ignore_errors=True)
        if self._worker.is_alive():
            self._worker.join(timeout=30.0)
