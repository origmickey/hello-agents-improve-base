import time

from .response import ToolStatus


class CircuitBreaker:
    def __init__(self, failure_threshold=3, recovery_timeout=300):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._state = {}

    def is_open(self, name):
        item = self._state.get(name)
        if not item:
            return False
        if item["failures"] < self.failure_threshold:
            return False
        return time.time() - item["last_failure"] < self.recovery_timeout

    def record_result(self, name, response):
        item = self._state.setdefault(name, {"failures": 0, "last_failure": 0})
        if response.status == ToolStatus.ERROR:
            item["failures"] += 1
            item["last_failure"] = time.time()
        else:
            item["failures"] = 0