"""
Statechart nodes that do their work in a thread of their own, so slow work does not hold
up the ticks.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import Any, Callable

from cramph.node import SucceedsOnObservingTrue, FailsOnObservingFalse
from cramph.data_types import ObservationStateValue
from cramph.node import StatechartNode

logger = logging.getLogger(__name__)


# %% threaded nodes


@dataclass(eq=False, repr=False, kw_only=True)
class ThreadedNode(StatechartNode, ABC):
    """
    Every time it starts, does the work :meth:`bind_work` returns in a daemon thread of
    its own, and keeps what that returned or raised for :meth:`on_tick`. The thread runs
    on when this node ends, but the outcome of work a later start superseded is
    discarded.

    .. warning:: The work :meth:`bind_work` returns is usually not serializable, so such a node only
        works in a locally ticked statechart.
    """

    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    """
    The thread the work of the latest start runs in, from the start of this node on.
    """

    _result: Any = field(default=None, init=False, repr=False)
    """
    What the work of the latest start returned, once it returned.
    """

    _error: BaseException | None = field(default=None, init=False, repr=False)
    """
    What the work of the latest start raised, if it raised.
    """

    _start_count: int = field(default=0, init=False, repr=False)
    """
    How often this node started; only the work of the latest start keeps its outcome.
    """

    @abstractmethod
    def bind_work(self) -> Callable[[], Any]:
        """
        Called on the tick thread every time this node starts.

        :return: The work the thread of this start does, whose return value
            :meth:`on_tick` observes. It reads nothing of this node that a later start
            changes, since its thread may run only after that start: bind it now.
        """

    @property
    def has_finished(self) -> bool:
        """
        :return: Whether the work of the latest start returned or raised.
        """
        return self._thread is not None and not self._thread.is_alive()

    def on_start(self) -> None:
        """
        Start the work :meth:`bind_work` returns in a new thread, superseding the work
        of any earlier start.
        """
        work = self.bind_work()
        self._result = None
        self._error = None
        self._start_count += 1
        self._thread = threading.Thread(
            target=self._do_work_and_keep_outcome,
            kwargs={"work": work, "start_number": self._start_count},
            name=self.unique_name,
            daemon=True,
        )
        self._thread.start()

    def _do_work_and_keep_outcome(
        self, *, work: Callable[[], Any], start_number: int
    ) -> None:
        """
        Do `work` and keep what it returned or raised, unless this node started again
        since.

        :param work: The work :meth:`bind_work` returned for this start.
        :param start_number: Which start of this node `work` belongs to.
        """
        result = None
        error = None
        try:
            result = work()
        except BaseException as raised:  # noqa: BLE001 - handed to the tick
            error = raised
        if start_number != self._start_count:
            return
        self._result = result
        self._error = error


# %% function calls


@dataclass(eq=False, repr=False, kw_only=True)
class FunctionCall(SucceedsOnObservingTrue, FailsOnObservingFalse, ThreadedNode):
    """
    Calls a function once when it starts, in a thread of its own, and observes unknown
    while it runs.

    It succeeds once the function returned, and fails if it raised one of
    :attr:`failure_types`; any other exception is raised out of the tick.
    """

    function: Callable[[], Any]
    """
    The function to call.
    """

    failure_types: tuple[type[BaseException], ...] = ()
    """
    The exceptions that make this node fail rather than being raised out of the tick.
    """

    def bind_work(self) -> Callable[[], Any]:
        return self.function

    def on_tick(self) -> ObservationStateValue:
        """
        Observe whether the function succeeded, once it returned or raised.

        :raises BaseException: What the function raised, unless it is one of
            :attr:`failure_types`.
        """
        if not self.has_finished:
            return ObservationStateValue.UNKNOWN
        if self._error is None:
            return ObservationStateValue.TRUE
        if isinstance(self._error, self.failure_types):
            logger.info("%s failed: %s", self.unique_name, self._error)
            return ObservationStateValue.FALSE
        raise self._error
