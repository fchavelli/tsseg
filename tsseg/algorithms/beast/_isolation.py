# SPDX-License-Identifier: AGPL-3.0-only
"""Run unsafe native inference in a fresh process, with explicit failures."""

from __future__ import annotations

import multiprocessing
import time


def _worker(connection, function, args):
    try:
        connection.send((True, function(*args)))
    except BaseException as error:
        connection.send((False, f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def _run_in_subprocess(function, *args, timeout=None):
    """Spawn an importable callable and reject crashes, errors and timeouts.

    ``None`` leaves runtime unbounded. No native library is loaded here.
    """
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, function, args))
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        process.start()
        writer.close()
        if not reader.poll(timeout):
            raise RuntimeError("BEAST isolated inference exceeded native_timeout")
        try:
            success, result = reader.recv()
        except EOFError as error:
            raise RuntimeError(
                "BEAST isolated worker exited without a result"
            ) from error
        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        process.join(remaining)
        if process.is_alive():
            raise RuntimeError("BEAST isolated inference exceeded native_timeout")
        if process.exitcode != 0:
            raise RuntimeError(
                f"BEAST isolated worker exited with code {process.exitcode}"
            )
        if not success:
            raise RuntimeError(f"BEAST isolated inference failed: {result}")
        return result
    finally:
        reader.close()
        writer.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
