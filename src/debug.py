#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   debug.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/05 09:17:02 by junruan             #+#    #+#            #
#   Updated: 2026/06/22 15:34:00 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from __future__ import annotations

from collections.abc import Iterable
from pydantic import BaseModel

RESET = "\033[0m"
BOLD = "\033[1m"

SM_COLOR = "\033[34m"  # 蓝色
SCHEMA_COLOR = "\033[35m"  # 紫色
TOKEN_COLOR = "\033[36m"  # 青色
HIGHLIGHT_COLOR = "\033[93m"  # 亮黄
OK_COLOR = "\033[32m"  # 绿色
ERROR_COLOR = "\033[31m"  # 红色
MUTED_COLOR = "\033[90m"  # 灰色


class DebugPrinter(BaseModel):
    enabled: bool = False

    def _color(self, text: str, color: str) -> str:
        """Wrap text in ANSI escape codes.

        Args:
            text: Plain text to colorize.
            color: ANSI color prefix to apply.

        Returns:
            The formatted ANSI string.
        """
        return f"{color}{text}{RESET}"

    def _source_color(self, source: str) -> str:
        """Return the display color associated with a debug source.

        Args:
            source: Debug source label such as ``"sm"`` or ``"schema"``.

        Returns:
            The ANSI color code used for that source.
        """
        if source.lower() == "sm":
            return SM_COLOR
        return SCHEMA_COLOR

    def _format_expected(self, expected: object) -> str:
        """Convert an expected-value container into readable debug text.

        Args:
            expected: Expected value or collection of values.

        Returns:
            A compact string representation suitable for logs.
        """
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
        """Print a colored token validation line when debugging is enabled.

        Args:
            source: Validation source label.
            token: Token text being reported.
            valid: Whether the token is valid, invalid, or still pending.
            matched: Whether this token is the one currently being examined.
            note: Optional note appended to the log line.
        """
        if not self.enabled:
            return

        source_label = self._color(source.upper(), self._source_color(source))
        token_color = OK_COLOR if valid is True else ERROR_COLOR
        if valid is None:
            token_color = TOKEN_COLOR
        if matched:
            token_color = OK_COLOR

        status = "PENDING"
        if valid is True:
            status = "VALID"
        elif valid is False:
            status = "INVALID"

        line = (
            f"{self._color(f'[{source_label}]', BOLD)} "
            "token:"
            f"{self._color(repr(token), token_color)} "
            "status:"
            f"{self._color(status, token_color)}"
        )
        if note:
            line += f" note={self._color(note, MUTED_COLOR)}"
        print(line)

    def match(
        self,
        *,
        source: str,
        expected: object,
        actual: str,
        state: str,
    ) -> None:
        """Print a mismatch between expected and observed input.

        Args:
            source: Validation source label.
            expected: Allowed values at the current step.
            actual: Actual character or token received.
            state: State-machine or schema state name.
        """
        if not self.enabled:
            return

        source_label = self._color(source.upper(), self._source_color(source))
        expected_text = self._color(self._format_expected(expected), OK_COLOR)
        actual_text = self._color(repr(actual), ERROR_COLOR)
        state_text = self._color(state, MUTED_COLOR)
        print(
            f"{self._color(f'[{source_label}]', BOLD)} "
            "expected:"
            f"{expected_text}"
            "actual:"
            f"{actual_text} "
            "state:"
            f"{state_text}"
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
        """Print a one-line summary for the current decoding step.

        Args:
            token_index: One-based position of the generated token.
            token: Token selected at this step.
            sm_state: Current JSON state-machine state.
            schema_phase: Current semantic schema phase.
            buffer: Buffered text being accumulated inside a JSON string or
                literal.
        """
        if not self.enabled:
            return

        print(
            f"{self._color('[STEP]', BOLD)} "
            "index:"
            f"{self._color(str(token_index), TOKEN_COLOR)} "
            "token:"
            f"{self._color(repr(token), TOKEN_COLOR)} "
            "State Machine:"
            f"{self._color(sm_state, SM_COLOR)} "
            "Schema:"
            f"{self._color(schema_phase, SCHEMA_COLOR)} "
            "buffer:"
            f"{self._color(repr(buffer), MUTED_COLOR)}"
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
        """Print a failure report when constrained decoding gets stuck.

        Args:
            sm_state: Current JSON state-machine state.
            schema_phase: Current semantic schema phase.
            buffer: Buffered partial token content.
            allowed_chars: Characters still accepted by the state machine.
            allowed_strings: Strings or literals still accepted by the schema.
        """
        if not self.enabled:
            return

        print(
            f"{self._color('[ERROR]', BOLD)} "
            f"no valid token available "
            "State Machine"
            f"{self._color(sm_state, SM_COLOR)} "
            "Schema:"
            f"{self._color(schema_phase, SCHEMA_COLOR)} "
            "buffer:"
            f"{self._color(repr(buffer), OK_COLOR)}"
        )
        print(
            f"  expected sm chars"
            f"{self._color(self._format_expected(allowed_chars), OK_COLOR)}"
        )
        print(
            f"  expected schema"
            f"{self._color(self._format_expected(allowed_strings), OK_COLOR)}"
        )


def debug_token(token: str, in_sm: bool, is_valid: bool) -> None:
    """Print a quick token validation message for ad-hoc debugging.

    Args:
        token: Token being inspected.
        in_sm: Whether the token belongs to the state-machine side.
        is_valid: Whether the token passed validation.
    """
    printer = DebugPrinter(enabled=True)
    printer.token("sm" if in_sm else "schema", token, valid=is_valid)


def debug_progress(
    tokens: list[str], current_index: int, is_valid: list[bool]
) -> None:
    """Print validation status for a token sequence.

    Args:
        tokens: Tokens to display in order.
        current_index: Index of the token currently highlighted.
        is_valid: Per-token validity flags aligned with ``tokens``.
    """
    printer = DebugPrinter(enabled=True)
    for i, tok in enumerate(tokens):
        printer.token(
            "sm",
            tok,
            valid=is_valid[i],
            matched=i == current_index,
            note="current" if i == current_index else "",
        )
