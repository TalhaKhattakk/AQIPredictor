"""Keeps the newest page data in memory, so that visitors do not wait for Hopsworks every time."""

import sys
import threading
import time

FRESH = 20 * 60  # seconds: newer data is shown as it is
USABLE = 2 * 60 * 60  # up to this age it is still shown, while newer data is read in the background


class Latest:
    def __init__(self, collect):
        self._collect = collect
        self._lock = threading.Lock()  # one read at a time
        self._data, self._read_at = None, 0.0

    def _younger_than(self, seconds):
        return self._data is not None and time.time() - self._read_at < seconds

    def ready(self):
        """True if there is something to show without waiting."""
        return self._younger_than(USABLE)

    def _read(self):
        data = self._collect()
        self._data, self._read_at = data, time.time()

    def _read_in_background(self):
        try:
            self._read()
        except Exception as exc:  # the old data stays, and the next visit tries again
            print(f"dashboard: background read failed, {type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            self._lock.release()

    def get(self):
        if self._younger_than(FRESH):
            return self._data
        if self.ready():
            if self._lock.acquire(blocking=False):
                threading.Thread(target=self._read_in_background, daemon=True).start()
            return self._data
        with self._lock:
            if not self.ready():  # another visitor may have read it while this one waited
                self._read()
            return self._data
