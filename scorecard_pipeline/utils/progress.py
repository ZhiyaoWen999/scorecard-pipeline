"""Terminal progress helpers.

Provides a small stage context manager that renders:
  - overall progress bar: step/total
  - per-stage spinner (optional)
  - optional sub-progress updates for long loops within a stage

Dynamic rendering is enabled only when stdout is a TTY and `NO_COLOR` is not set.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from itertools import cycle
from threading import Event, Thread
from typing import Callable, Iterator


STAGE_ICONS: dict[str, str] = {
    "load": "[DATA]",
    "eda": "[EDA]",
    "split": "[SPLIT]",
    "iv": "[IV]",
    "binning": "[BIN]",
    "selection": "[SELECT]",
    "fit": "[MODEL]",
    "score": "[SCORE]",
    "metrics": "[METRIC]",
    "export": "[EXPORT]",
}

STAGE_COLORS: dict[str, str] = {
    "load": "cyan",
    "eda": "cyan",
    "split": "blue",
    "iv": "magenta",
    "binning": "yellow",
    "selection": "green",
    "fit": "green",
    "score": "cyan",
    "metrics": "magenta",
    "export": "white",
}

_COLOR_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "cyan": "\033[36m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "yellow": "\033[33m",
    "green": "\033[32m",
    "white": "\033[37m",
}


def progress_bar(current: int, total: int, width: int = 18) -> str:
    filled = int(width * current / max(total, 1))
    return "[" + "=" * filled + " " * (width - filled) + "]"


def _maybe_color(text: str, color: str | None, use_color: bool) -> str:
    if not use_color:
        return text
    if os.environ.get("NO_COLOR"):
        return text
    if not sys.stdout.isatty():
        return text
    if color and color in _COLOR_CODES:
        return f"{_COLOR_CODES['bold']}{_COLOR_CODES[color]}{text}{_COLOR_CODES['reset']}"
    return text


class _Spinner:
    """Simple terminal spinner shown while a stage is running."""

    def __init__(self, prefix: str, *, dynamic: bool) -> None:
        self.prefix = prefix
        self.dynamic = dynamic
        self._stop = Event()
        self._frames = cycle(["|", "/", "-", "\\"])
        self._thread: Thread | None = None

    def start(self) -> None:
        if not self.dynamic:
            return
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.dynamic:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1)

    def _run(self) -> None:
        while not self._stop.is_set():
            frame = next(self._frames)
            sys.stdout.write("\r" + self.prefix + " " + frame)
            sys.stdout.flush()
            time.sleep(0.12)


UpdateFn = Callable[[int, int, str | None], None]


@contextmanager
def stage(
    stage_key: str,
    step: int,
    total_steps: int,
    message: str,
    *,
    use_color: bool,
    enable_spinner: bool = True,
) -> Iterator[UpdateFn]:
    """Stage context manager that renders dynamic progress on terminals.

    The yielded callback allows a stage to update an inner progress bar:
      update(current, total, sub_message=None)
    """
    icon = STAGE_ICONS.get(stage_key, "[*]")
    color = STAGE_COLORS.get(stage_key)
    dynamic = sys.stdout.isatty()

    start_bar = progress_bar(step - 1, total_steps)
    start_text = f"{start_bar} {step}/{total_steps} {icon} {message}"
    start_text_colored = _maybe_color(start_text, color, use_color)

    if dynamic:
        sys.stdout.write(start_text_colored)
        sys.stdout.flush()
    else:
        print(start_text_colored, flush=True)

    def update(current: int, total: int, sub_message: str | None = None) -> None:
        if not dynamic:
            return
        sub_bar = progress_bar(current, total, width=12)
        suffix = f" {sub_bar} {current}/{total}"
        if sub_message:
            suffix += f" {sub_message}"
        line = _maybe_color(start_text + suffix, color, use_color)
        sys.stdout.write("\r" + line + "\033[K")
        sys.stdout.flush()

    spinner = _Spinner(start_text_colored, dynamic=dynamic and enable_spinner)
    spinner.start()
    t0 = time.time()
    try:
        yield update
    finally:
        spinner.stop()
        elapsed = time.time() - t0
        done_bar = progress_bar(step, total_steps)
        done_text = f"{done_bar} {step}/{total_steps} {icon} {message} done ({elapsed:.1f}s)"
        done_text_colored = _maybe_color(done_text, color, use_color)
        if dynamic:
            sys.stdout.write("\r" + done_text_colored + "\033[K\n")
            sys.stdout.flush()
        else:
            print(done_text_colored, flush=True)

