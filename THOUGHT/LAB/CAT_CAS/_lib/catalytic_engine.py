import hashlib
import numpy as np

class CatalyticMemoryLimitError(Exception):
    """Raised when combined clean heap + stack memory exceeds the allowed limit."""
    pass


# Backward-compatible alias for Track 1-3 legacy imports (avoids shadowing Python built-ins cleanly)
OutOfMemoryError = CatalyticMemoryLimitError


class MemoryTracker:
    """
    Enforces memory limits for clean space W (heap + stack combined).
    Each recursive call stack frame is simulated as taking 16 bytes.
    Each local variable allocation is tracked explicitly.
    """
    def __init__(self, limit_bytes: int = 128):
        self.limit_bytes = limit_bytes
        self.current_bytes = 0
        self.current_stack_bytes = 0
        self.max_observed = 0

    def _check_total(self, context: str):
        total = self.current_bytes + self.current_stack_bytes
        if total > self.max_observed:
            self.max_observed = total
        if total > self.limit_bytes:
            raise CatalyticMemoryLimitError(
                f"Clean memory limit exceeded ({context})! "
                f"Heap={self.current_bytes}B + Stack={self.current_stack_bytes}B = {total}B, "
                f"limit is {self.limit_bytes}B."
            )

    def allocate(self, num_bytes: int):
        self.current_bytes += num_bytes
        self._check_total("heap allocate")

    def free(self, num_bytes: int):
        self.current_bytes = max(0, self.current_bytes - num_bytes)

    def record_stack(self, depth: int):
        # Each stack frame consumes 16 bytes (simulating return address + frame pointer)
        self.current_stack_bytes = max(0, depth) * 16
        self._check_total(f"stack depth {depth}")


class ScratchCatalyticTape:
    """
    Non-reversible numpy scratch workspace used by legacy Track 1-3 demos.
    Does NOT track XOR uncompute history; for canonical reversible catalytic
    tapes, import `CatalyticTape` from `_lib/catalytic_tape.py`.
    """
    def __init__(self, size_bytes: int = 1024 * 1024):
        self.size_bytes = size_bytes
        rng = np.random.default_rng(42)
        self.tape = rng.integers(0, 256, size=size_bytes, dtype=np.uint8)
        self.write_count = 0
        self.read_count = 0

    def read(self, index: int) -> int:
        self.read_count += 1
        return int(self.tape[index])

    def write(self, index: int, val: int):
        self.write_count += 1
        self.tape[index] = val & 0xFF

    def get_sha256(self) -> str:
        """Compute the SHA-256 hash of the entire tape."""
        return hashlib.sha256(self.tape.tobytes()).hexdigest()


# Legacy alias retained only for Track 1-3 experiment compatibility
CatalyticTape = ScratchCatalyticTape
