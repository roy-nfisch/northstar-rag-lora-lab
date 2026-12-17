"""Small, process-local counters without questions, replies or user identifiers."""

from threading import Lock
from time import monotonic


class Monitor:
    """Keep bounded aggregate measurements for the single-worker local app."""

    def __init__(self):
        self.lock = Lock()
        self.started = monotonic()
        self.requests = 0
        self.client_errors = 0
        self.server_errors = 0
        self.seconds = 0.0
        self.outcomes = {
            mode: dict.fromkeys(("answered", "abstained", "rejected"), 0)
            for mode in ("baseline", "hybrid")
        }

    def request(self, status, seconds):
        """Count completed requests and response-header latency, including errors."""
        with self.lock:
            self.requests += 1
            self.client_errors += 400 <= status < 500
            self.server_errors += status >= 500
            self.seconds += seconds

    def answers(self, answers):
        """Count fixed answer categories only; never retain the answer objects."""
        with self.lock:
            for mode, answer in answers.items():
                self.outcomes[mode][answer.status] += 1

    def snapshot(self):
        """Copy the counters so callers cannot change the stored measurements."""
        with self.lock:
            return {
                "uptime_seconds": round(monotonic() - self.started, 3),
                "requests": self.requests,
                "client_errors": self.client_errors,
                "server_errors": self.server_errors,
                "mean_response_seconds": round(self.seconds / self.requests, 6)
                if self.requests
                else 0.0,
                "answers": {
                    mode: counts.copy() for mode, counts in self.outcomes.items()
                },
            }

    def prometheus(self):
        """Export only fixed metric names, categories and numeric values."""
        snapshot = self.snapshot()
        lines = []
        for name, kind, key, description in (
            (
                "northstar_http_requests_total",
                "counter",
                "requests",
                "Completed HTTP requests, including monitoring.",
            ),
            (
                "northstar_http_client_errors_total",
                "counter",
                "client_errors",
                "HTTP responses with status 4xx.",
            ),
            (
                "northstar_http_server_errors_total",
                "counter",
                "server_errors",
                "HTTP responses with status 5xx or unhandled failures.",
            ),
            (
                "northstar_mean_response_seconds",
                "gauge",
                "mean_response_seconds",
                "Mean response-header latency since process startup.",
            ),
            (
                "northstar_uptime_seconds",
                "gauge",
                "uptime_seconds",
                "Seconds since app startup.",
            ),
        ):
            lines.extend(
                (
                    f"# HELP {name} {description}",
                    f"# TYPE {name} {kind}",
                    f"{name} {snapshot[key]}",
                )
            )
        lines.extend(
            (
                "# HELP northstar_answers_total Answer outcomes, not factual correctness.",
                "# TYPE northstar_answers_total counter",
            )
        )
        for mode, counts in snapshot["answers"].items():
            for status, count in counts.items():
                lines.append(
                    f'northstar_answers_total{{mode="{mode}",status="{status}"}} {count}'
                )
        return "\n".join(lines) + "\n"
