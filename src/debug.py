#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   debug.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/05 09:17:02 by junruan             #+#    #+#            #
#   Updated: 2026/06/05 09:51:14 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from __future__ import annotations

from collections.abc import Iterable


class DebugPrinter:
    RESET = "\033[0m"
    BOLD = "\033[1m"

    SM_COLOR = "\033[34m"
    SCHEMA_COLOR = "\033[35m"
    TOKEN_COLOR = "\033[36m"
    HIGHLIGHT_COLOR = "\033[93m"
    OK_COLOR = "\033[32m"
    ERROR_COLOR = "\033[31m"
    MUTED_COLOR = "\033[90m"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def _color(self, text: str, color: str) -> str:
        return f"{color}{text}{self.RESET}"

    def _source_color(self, source: str) -> str:
        if source.lower() == "sm":
            return self.SM_COLOR
        return self.SCHEMA_COLOR

    def _format_expected(self, expected: object) -> str:
        if expected is None:
            return "?"
        if isinstance(expected, str):
            return repr(expected)
        if isinstance(expected, Iterable):
            values = [repr(item) for item in list(expected)]
            if not values:
                return "[]"
            if len(values) > 8:
                values = values[:8] + ["..."]
            return "[" + ", ".join(values) + "]"
        return repr(expected)

    def token(
        self,
        source: str,
        token: str,
        *,
        valid: bool | None = None,
        matched: bool = False,
        note: str = "",
    ) -> None:
        if not self.enabled:
            return

        source_label = self._color(source.upper(), self._source_color(source))
        token_color = self.OK_COLOR if valid is True else self.ERROR_COLOR
        if valid is None:
            token_color = self.TOKEN_COLOR
        if matched:
            token_color = self.HIGHLIGHT_COLOR

        status = "PENDING"
        if valid is True:
            status = "VALID"
        elif valid is False:
            status = "INVALID"

        line = (
            f"{self._color(f'[{source_label}]', self.BOLD)} "
            f"token={self._color(repr(token), token_color)} "
            f"status={self._color(status, token_color)}"
        )
        if note:
            line += f" note={self._color(note, self.MUTED_COLOR)}"
        print(line)

    def match(
        self,
        *,
        source: str,
        expected: object,
        actual: str,
        state: str,
    ) -> None:
        if not self.enabled:
            return

        source_label = self._color(source.upper(), self._source_color(source))
        expected_text = self._color(self._format_expected(expected), self.OK_COLOR)
        actual_text = self._color(repr(actual), self.ERROR_COLOR)
        state_text = self._color(state, self.MUTED_COLOR)
        print(
            f"{self._color(f'[{source_label}]', self.BOLD)} "
            f"expected={expected_text} actual={actual_text} "
            f"state={state_text}"
        )

    def step(
        self,
        *,
        token_index: int,
        token: str,
        sm_state: str,
        schema_phase: str,
        buffer: str,
    ) -> None:
        if not self.enabled:
            return

        print(
            f"{self._color('[STEP]', self.BOLD)} "
            f"idx={self._color(str(token_index), self.HIGHLIGHT_COLOR)} "
            f"token={self._color(repr(token), self.TOKEN_COLOR)} "
            f"sm={self._color(sm_state, self.SM_COLOR)} "
            f"schema={self._color(schema_phase, self.SCHEMA_COLOR)} "
            f"buffer={self._color(repr(buffer), self.MUTED_COLOR)}"
        )

    def no_valid_token(
        self,
        *,
        sm_state: str,
        schema_phase: str,
        buffer: str,
        allowed_chars: Iterable[str],
        allowed_strings: object,
    ) -> None:
        if not self.enabled:
            return

        print(
            f"{self._color('[ERROR]', self.BOLD)} "
            f"no valid token available "
            f"sm={self._color(sm_state, self.SM_COLOR)} "
            f"schema={self._color(schema_phase, self.SCHEMA_COLOR)} "
            f"buffer={self._color(repr(buffer), self.MUTED_COLOR)}"
        )
        print(
            f"  expected sm chars"
            f"{self._color(self._format_expected(allowed_chars), self.OK_COLOR)}"
        )
        print(
            f"  expected schema"
            f"{self._color(self._format_expected(allowed_strings), self.OK_COLOR)}"
        )


def debug_token(token: str, in_sm: bool, is_valid: bool) -> None:
    printer = DebugPrinter(enabled=True)
    printer.token("sm" if in_sm else "schema", token, valid=is_valid)


def debug_progress(tokens: list[str], current_index: int, is_valid: list[bool]) -> None:
    printer = DebugPrinter(enabled=True)
    for i, tok in enumerate(tokens):
        printer.token(
            "sm",
            tok,
            valid=is_valid[i],
            matched=i == current_index,
            note="current" if i == current_index else "",
        )
