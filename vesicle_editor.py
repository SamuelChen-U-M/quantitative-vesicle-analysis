"""Bounded per-image undo snapshots, independent of Qt."""
import numpy as np

class MaskHistory:
    def __init__(self, max_bytes=128 * 1024 * 1024, max_steps=50):
        self.max_bytes, self.max_steps = max_bytes, max_steps
        self.snapshots = []

    def clear(self):
        self.snapshots.clear()

    def push(self, mask):
        if self.snapshots and np.array_equal(self.snapshots[-1], mask):
            return
        self.snapshots.append(mask.copy())
        while len(self.snapshots) > 1 and (len(self.snapshots) > self.max_steps or
               sum(x.nbytes for x in self.snapshots) > self.max_bytes):
            self.snapshots.pop(0)

    def undo(self, current):
        while self.snapshots:
            previous = self.snapshots.pop()
            if not np.array_equal(previous, current):
                return previous
        return None
