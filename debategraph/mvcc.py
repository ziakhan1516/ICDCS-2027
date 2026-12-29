"""Phase 5 -- snapshot-isolation (MVCC) around the store.

Round r reads an immutable view S_r pinned at the round boundary. Concurrent agent
writes land in a staging store guarded by a lock and are merged into the committed store
only when the next snapshot is taken. Retrieval and gating logic are untouched by this
layer -- it only decides *which* store object each side sees.

With `enabled=False` the manager degrades to a single shared store protected by one lock
(the "locks" control condition in the consistency ablation).
"""
from __future__ import annotations

import threading

from .contract import MemoryView
from .store import MemoryStore


class SnapshotManager:
    def __init__(self, store: MemoryStore, enabled: bool = True):
        self.enabled = enabled
        self._lock = threading.Lock()
        self._committed = store
        self._view = store.clone() if enabled else store
        self._staging = store.clone() if enabled else store
        self._round_id = 0
        self._version = 0

    # -- read side ---------------------------------------------------------
    @property
    def store(self) -> MemoryStore:
        """The pinned read view for the current round."""
        return self._view

    @property
    def committed(self) -> MemoryStore:
        return self._committed

    # -- write side --------------------------------------------------------
    def staging(self) -> MemoryStore:
        return self._staging

    @property
    def lock(self) -> threading.Lock:
        """Writers must hold this while mutating the staging store."""
        return self._lock

    # -- round boundary ----------------------------------------------------
    def snapshot(self, round_id: int) -> MemoryView:
        """Merge buffered writes, then pin a fresh coherent view for `round_id`."""
        with self._lock:
            if self.enabled:
                self._committed = self._staging
                self._staging = self._committed.clone()
                self._view = self._committed.clone()
            self._round_id = round_id
            self._version += 1
            return MemoryView(round_id=round_id, version=self._version,
                              n_episodes=len(self._view.episodes),
                              n_edges=len(self._view.edges))
