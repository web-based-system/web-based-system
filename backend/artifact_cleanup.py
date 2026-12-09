"""Remove only privately owned artifact folders, recoverably staged beside them."""

import os
import re
import shutil
import stat
import uuid
from pathlib import Path


PREFIXES = {"models": "model_", "experiments": "exp_", "unlearning": "unl_", "ablation": "abl_"}
STAGING_ROOT = ".pending-deletions"


def _filesystem_root(root):
    """Use Windows extended paths when temporary names exceed MAX_PATH."""
    path = Path(os.path.abspath(root))
    value = str(path)
    if os.name != "nt" or value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def _directory(path):
    """Inspect a directory without following reparse points or symlinks."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if (not stat.S_ISDIR(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError(f"실제 폴더가 아닙니다: {path.name}")
    return True


def _owned_path(root, bucket, identifier):
    prefix = PREFIXES.get(bucket)
    if prefix is None or not re.fullmatch(prefix + r"[0-9a-f]{32}", identifier):
        raise ValueError(f"결과 경로에 사용할 수 없는 ID입니다: {identifier}")
    return root / bucket / identifier


def _file_count(directory, device):
    """Reject unsafe trees before any recursive operation."""
    count = 0
    pending = [directory]
    while pending:
        current = pending.pop()
        for entry in current.iterdir():
            info = entry.lstat()
            if (info.st_dev != device
                    or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError(f"결과 폴더에 외부 연결이 있습니다: {entry.name}")
            if stat.S_ISDIR(info.st_mode):
                pending.append(entry)
            elif stat.S_ISREG(info.st_mode):
                count += 1
            else:
                raise ValueError(f"결과 폴더에 일반 파일이 아닌 항목이 있습니다: {entry.name}")
    return count


def pending_directory(root, database_key):
    return _filesystem_root(root) / STAGING_ROOT / database_key


class StagedArtifacts:
    """Keep renamed directories available until the database decision is durable."""

    def __init__(self, root, batch):
        self.root = root
        self.batch = batch
        self.entries = {}
        self.counts = {}

    def restore(self):
        for source, destination in reversed(self.entries.items()):
            if _directory(destination):
                if _directory(source):
                    raise FileExistsError(f"기존 결과 폴더가 이미 있습니다: {source.name}")
                destination.rename(source)
        self._remove_empty()

    def purge(self):
        deleted_files = 0
        remaining = 0
        for source, destination in self.entries.items():
            try:
                folders = (self.root, self.batch.parent.parent, self.batch.parent,
                           self.batch, destination.parent, destination)
                if all(_directory(folder) for folder in folders):
                    expected = self.root.resolve() / destination.relative_to(self.root)
                    if destination.resolve() != expected:
                        raise ValueError("임시 삭제 폴더가 지정된 경로를 벗어났습니다.")
                    info = destination.stat()
                    if info.st_dev != self.root.stat().st_dev:
                        raise ValueError("임시 삭제 폴더가 다른 디스크에 있습니다.")
                    _file_count(destination, info.st_dev)
                    shutil.rmtree(destination)
                deleted_files += self.counts.get(source, 0)
            except (OSError, ValueError):
                remaining += 1
        self._remove_empty()
        return deleted_files, remaining

    def _remove_empty(self):
        if self.batch is None:
            return
        for bucket in PREFIXES:
            try:
                (self.batch / bucket).rmdir()
            except OSError:
                pass
        try:
            self.batch.rmdir()
        except OSError:
            pass


def stage(root, database_key, owners):
    root = _filesystem_root(root)
    sources = [_owned_path(root, bucket, identifier) for bucket, identifier in dict.fromkeys(owners)]
    if not _directory(root):
        return StagedArtifacts(root, None)

    counts = {}
    for source in sources:
        if not _directory(source.parent) or not _directory(source):
            continue
        if source.resolve().parent != root.resolve() / source.parent.name:
            raise ValueError(f"결과 폴더가 지정된 경로를 벗어났습니다: {source.name}")
        device = root.stat().st_dev
        if source.stat().st_dev != device:
            raise ValueError(f"결과 폴더가 다른 디스크에 있습니다: {source.name}")
        counts[source] = _file_count(source, device)
    if not counts:
        return StagedArtifacts(root, None)

    pending = pending_directory(root, database_key)
    for folder in (pending.parent, pending):
        if not _directory(folder):
            folder.mkdir()
    batch = pending / uuid.uuid4().hex
    batch.mkdir()
    staged = StagedArtifacts(root, batch)
    try:
        for source, count in counts.items():
            destination = batch / source.parent.name / source.name
            destination.parent.mkdir(exist_ok=True)
            source.rename(destination)
            staged.entries[source] = destination
            staged.counts[source] = count
    except OSError:
        staged.restore()
        raise
    return staged


def recover(root, database_key, is_registered):
    """For this database, restore uncommitted moves and finish committed purges."""
    root = _filesystem_root(root)
    pending = pending_directory(root, database_key)
    if not all(_directory(path) for path in (root, pending.parent, pending)):
        return
    for batch in pending.iterdir():
        if not re.fullmatch(r"[0-9a-f]{32}", batch.name) or not _directory(batch):
            continue
        cleanup = StagedArtifacts(root, batch)
        for bucket in PREFIXES:
            if not _directory(batch / bucket):
                continue
            for moved in (batch / bucket).iterdir():
                original = _owned_path(root, bucket, moved.name)
                if not _directory(moved):
                    continue
                if is_registered(bucket, moved.name):
                    if not _directory(original.parent):
                        original.parent.mkdir()
                    if _directory(original):
                        raise FileExistsError(f"기존 결과 폴더가 이미 있습니다: {original.name}")
                    moved.rename(original)
                else:
                    cleanup.entries[original] = moved
        cleanup.purge()
