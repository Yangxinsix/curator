"""One JSON document on stdout. Progress and diagnostics belong on stderr."""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from typing import Callable


def _error(kind, message):
    return json.dumps({"ok": False, "status": "failed", "error": {
        "type": kind, "message": message
    }}, ensure_ascii=False)


class ArgumentParser(argparse.ArgumentParser):
    """Report syntax errors in the same format as execution failures."""

    def parse_known_args(self, args=None, namespace=None):
        self.json_output = "--json" in (sys.argv[1:] if args is None else args)
        return super().parse_known_args(args, namespace)

    def error(self, message):
        if getattr(self, "json_output", False):
            print(_error("ArgumentError", message))
            self.exit(2)
        super().error(message)


def run_cli(callback: Callable[[], dict], *, json_output: bool = True) -> int:
    """Run a synchronous command at the console boundary, including imports."""
    try:
        with redirect_stdout(sys.stderr):
            result = callback()
            if not isinstance(result, dict):
                raise TypeError("Expected a result dictionary from Curator")
            payload = json.dumps(result, allow_nan=False, ensure_ascii=False,
                                 indent=None if json_output else 2)
        print(payload)
        return 0 if result.get("ok", True) else 1
    except Exception as exc:
        if json_output:
            print(_error(type(exc).__name__, str(exc)))
        else:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
