"""Nonblocking vnode notifications with a conservative scan fallback."""

from __future__ import annotations

import os
import select
import time
from contextlib import ExitStack


class SourceEvents:
    def __init__(self):
        self.resources = ExitStack()
        self.queue = None
        self.deadline = 0
        self.count = 0

    def close(self):
        self.resources.close()
        self.queue = None
        self.count = 0

    def arm(self, scan, settings):
        self.close()
        if (
            not hasattr(select, "kqueue")
            or not hasattr(os, "O_EVTONLY")
            or scan.failed_files
            or scan.cleanup_skipped_roots
        ):
            return
        paths = set(scan.directories)
        paths.update(item.path for item in scan.files)
        for directory in scan.directories:
            for name in settings.ignore_files:
                rule = directory / name
                if rule.is_file() and not rule.is_symlink():
                    paths.add(rule)
        if not paths or len(paths) > 32768:
            return
        try:
            self.queue = select.kqueue()
            self.resources.callback(self.queue.close)
            mask = (
                select.KQ_NOTE_WRITE
                | select.KQ_NOTE_DELETE
                | select.KQ_NOTE_RENAME
                | select.KQ_NOTE_ATTRIB
                | select.KQ_NOTE_REVOKE
                | select.KQ_NOTE_EXTEND
            )
            for path in paths:
                fd = os.open(path, os.O_EVTONLY | os.O_NOFOLLOW)
                self.resources.callback(os.close, fd)
                ev = select.kevent(
                    fd, filter=select.KQ_FILTER_VNODE, flags=select.KQ_EV_ADD | select.KQ_EV_CLEAR, fflags=mask
                )
                self.queue.control([ev], 0, 0)
            self.count = len(paths)
            self.deadline = time.monotonic() + 60
        except OSError:
            self.close()

    def clean(self, *, audit=True):
        if self.queue is None or (audit and time.monotonic() >= self.deadline):
            return False
        try:
            return not self.queue.control(None, 1, 0)
        except OSError:
            self.close()
            return False
