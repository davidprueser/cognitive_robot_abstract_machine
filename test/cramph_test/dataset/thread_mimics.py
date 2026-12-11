"""
A stand-in for :class:`threading.Thread` whose threads wait for the test before they
run, as threads the scheduler has not run yet.
"""

from __future__ import annotations

# %% Imports
import threading
from dataclasses import dataclass, field

from typing_extensions import Any, Callable

# %% threads held by the test


@dataclass(kw_only=True)
class ThreadsHeldByTheTest:
    """
    Creates threads that start at once but run their target only once the test released
    them, in the order they were created.

    Installed in place of :class:`threading.Thread`, it lets a test do something before
    a thread it started got to run.
    """

    thread_type: type[threading.Thread] = threading.Thread
    """
    The type of the threads it creates; :class:`threading.Thread` even while this
    replaces it.
    """

    releases: list[threading.Event] = field(default_factory=list)
    """
    Set by the test to let the n-th created thread run its target.
    """

    threads: list[threading.Thread] = field(default_factory=list)
    """
    The threads created, in order.
    """

    def create_thread(
        self,
        *,
        target: Callable[..., Any],
        kwargs: dict[str, Any],
        name: str,
        daemon: bool,
    ) -> threading.Thread:
        """
        :return: A thread that runs `target` with `kwargs` once the test released it,
            taking the arguments :class:`threading.Thread` takes.
        """
        release = threading.Event()
        self.releases.append(release)
        thread = self.thread_type(
            target=self.run_once_released,
            kwargs={
                "release": release,
                "target": target,
                "target_keyword_arguments": kwargs,
            },
            name=name,
            daemon=daemon,
        )
        self.threads.append(thread)
        return thread

    @staticmethod
    def run_once_released(
        *,
        release: threading.Event,
        target: Callable[..., Any],
        target_keyword_arguments: dict[str, Any],
    ) -> None:
        """
        Wait until `release` is set, then run `target` with `target_keyword_arguments`.
        """
        release.wait(timeout=10)
        target(**target_keyword_arguments)

    def run_thread_to_end(self, *, thread_number: int) -> None:
        """
        Release the thread created as `thread_number` (counted from 0) and wait until it
        ended.
        """
        self.releases[thread_number].set()
        self.threads[thread_number].join(timeout=10)
