#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_state.py                                        :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/14 22:49:28 by junruan             #+#    #+#            #
#   Updated: 2026/06/24 22:08:38 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum
from pydantic import BaseModel, ConfigDict


ALL_STRING_CHARS = set(chr(c) for c in range(32, 127)) - {'"', '\\'}
WHITESPACE = {" ", "\t", "\n"}
DIGITS = set("0123456789")


class JSONState(str, Enum):
    START = "start"
    AFTER_LBRACE = "after_lbrace"

    KEY_START = "key_start"
    KEY_INSIDE = "key_inside"
    AFTER_KEY = "after_key"

    VALUE_START = "value_start"
    STRING_VALUE_INSIDE = "string_value_inside"
    NUMBER_VALUE_INSIDE = "number_value_inside"
    BOOL_VALUE_INSIDE = "bool_value_inside"

    AFTER_VALUE = "after_value"
    AFTER_COMMA = "after_comma"

    END = "end"
    INVALID = "invalid"


class JSONStateMachine(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    state: JSONState = JSONState.START
    stack_depth: int = 0
    key_buffer: str = ""
    value_buffer: str = ""
    in_string_escape: bool = False
    bool_target: str | None = None
    bool_index: int = 0

    def save_state(self) -> tuple[
        JSONState, int, str, str, bool, str | None, int
    ]:
        """Snapshot mutable fields for fast save/restore.

        Returns:
            A tuple of all mutable state fields.
        """
        return (
            self.state,
            self.stack_depth,
            self.key_buffer,
            self.value_buffer,
            self.in_string_escape,
            self.bool_target,
            self.bool_index,
        )

    def restore_state(self, snapshot: tuple[
        JSONState, int, str, str, bool, str | None, int
    ]) -> None:
        """Restore mutable fields from a snapshot.

        Args:
            snapshot: A tuple previously returned by ``save_state``.
        """
        (
            self.state,
            self.stack_depth,
            self.key_buffer,
            self.value_buffer,
            self.in_string_escape,
            self.bool_target,
            self.bool_index,
        ) = snapshot

    def allowed_chars(self) -> set[str]:
        """Return the set of characters legal in the current JSON state.

        Returns:
            A set of single-character strings accepted by the current state.
        """
        if self.state == JSONState.START:
            return {"{"} | WHITESPACE
        if self.state in {
            JSONState.AFTER_LBRACE,
            JSONState.KEY_START,
        }:
            return {'"', "}"} | WHITESPACE
        if self.state == JSONState.KEY_INSIDE:
            return ALL_STRING_CHARS | {'"'}
        if self.state == JSONState.AFTER_KEY:
            return {":"} | WHITESPACE
        if self.state == JSONState.VALUE_START:
            return {'"', '{', '-', "t", "f"} | DIGITS | WHITESPACE
        if self.state == JSONState.STRING_VALUE_INSIDE:
            return ALL_STRING_CHARS | {'"', '\\'} | {'Ġ'}
        if self.state == JSONState.NUMBER_VALUE_INSIDE:
            return DIGITS | WHITESPACE | {",", "}", ".", "e", "E", "+", "-"}
        if self.state == JSONState.BOOL_VALUE_INSIDE:
            if self.bool_target is not None and self.bool_index < len(
                self.bool_target
            ):
                return {self.bool_target[self.bool_index]}
            return set()
        if self.state == JSONState.AFTER_VALUE:
            return {"}", ","} | WHITESPACE
        if self.state == JSONState.AFTER_COMMA:
            return WHITESPACE | {'"'}
        if self.state == JSONState.END:
            return WHITESPACE
        return set()

    def clone(self) -> "JSONStateMachine":
        """Return a deep copy of the state machine.

        Returns:
            A cloned ``JSONStateMachine`` with independent mutable state.
        """
        return self.model_copy(deep=True)

    def feed_char(self, char: str) -> bool:
        """Consume one character and advance the JSON state machine.

        Args:
            char: The next character to process.

        Returns:
            ``True`` if the character is valid in the current state, otherwise
            ``False``.
        """
        if self.state == JSONState.START:
            return self._from_start(char)

        if self.state == JSONState.AFTER_LBRACE:
            return self._from_after_lbrace(char)

        if self.state == JSONState.KEY_START:
            return self._from_key_start(char)

        if self.state == JSONState.KEY_INSIDE:
            return self._from_key_inside(char)

        if self.state == JSONState.AFTER_KEY:
            return self._from_after_key(char)

        if self.state == JSONState.VALUE_START:
            return self._from_value_start(char)

        if self.state == JSONState.STRING_VALUE_INSIDE:
            return self._from_string_value_inside(char)

        if self.state == JSONState.NUMBER_VALUE_INSIDE:
            return self._from_number_value_inside(char)

        if self.state == JSONState.BOOL_VALUE_INSIDE:
            return self._from_bool_value_inside(char)

        if self.state == JSONState.AFTER_VALUE:
            return self._from_after_value(char)

        if self.state == JSONState.AFTER_COMMA:
            return self._from_after_comma(char)

        return False

    def _from_key_start(self, char: str) -> bool:
        """Handle transitions from the key-start state.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        return self._from_after_lbrace(char)

    def _from_start(self, char: str) -> bool:
        """Handle transitions from the initial JSON state.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == "{":
            self.stack_depth = 1
            self.state = JSONState.AFTER_LBRACE
            return True

        self.state = JSONState.INVALID
        return False

    def _from_after_lbrace(self, char: str) -> bool:
        """Handle transitions right after an opening brace.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == '"':
            self.key_buffer = ""
            self.state = JSONState.KEY_INSIDE
            return True

        if char == "}":
            self.stack_depth -= 1
            if self.stack_depth == 0:
                self.state = JSONState.END
            else:
                self.state = JSONState.AFTER_VALUE
            return True

        self.state = JSONState.INVALID
        return False

    def _from_key_inside(self, char: str) -> bool:
        """Handle transitions while parsing an object key string.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char == '"':
            self.state = JSONState.AFTER_KEY
            return True

        self.key_buffer += char
        return True

    def _from_after_key(self, char: str) -> bool:
        """Handle transitions between a key and its value separator.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == ":":
            self.state = JSONState.VALUE_START
            return True

        self.state = JSONState.INVALID
        return False

    def _from_value_start(self, char: str) -> bool:
        """Handle transitions at the start of a JSON value.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == '"':
            self.value_buffer = ""
            self.state = JSONState.STRING_VALUE_INSIDE
            return True

        if char == "{":
            self.stack_depth += 1
            self.state = JSONState.AFTER_LBRACE
            return True

        if char == "-" or char.isdigit():
            self.value_buffer = char
            self.state = JSONState.NUMBER_VALUE_INSIDE
            return True

        if char == "t":
            self.value_buffer = "t"
            self.bool_target = "true"
            self.bool_index = 1
            self.state = JSONState.BOOL_VALUE_INSIDE
            return True

        if char == "f":
            self.value_buffer = "f"
            self.bool_target = "false"
            self.bool_index = 1
            self.state = JSONState.BOOL_VALUE_INSIDE
            return True

        self.state = JSONState.INVALID
        return False

    def _from_string_value_inside(self, char: str) -> bool:
        """Handle transitions while parsing a string value.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if self.in_string_escape:
            self.value_buffer += char
            self.in_string_escape = False
            return True

        if char == "\\":
            self.in_string_escape = True
            return True

        if char == '"':
            self.state = JSONState.AFTER_VALUE
            return True

        self.value_buffer += char
        return True

    def _from_number_value_inside(self, char: str) -> bool:
        """Handle transitions while parsing a numeric value.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isdigit() or char in ".eE+-":
            self.value_buffer += char
            return True

        if char.isspace():
            self.state = JSONState.AFTER_VALUE
            return True

        if char in ",}":
            self.state = JSONState.AFTER_VALUE
            return self._from_after_value(char)

        self.state = JSONState.INVALID
        return False

    def _from_bool_value_inside(self, char: str) -> bool:
        """Handle transitions while parsing a boolean literal.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if self.bool_target is None:
            self.state = JSONState.INVALID
            return False

        if self.bool_index >= len(self.bool_target):
            self.state = JSONState.AFTER_VALUE
            return self._from_after_value(char)

        expected = self.bool_target[self.bool_index]
        if char != expected:
            self.state = JSONState.INVALID
            return False

        self.value_buffer += char
        self.bool_index += 1
        if self.bool_index == len(self.bool_target):
            self.state = JSONState.AFTER_VALUE
            self.bool_target = None
            self.bool_index = 0
        return True

    def _from_after_value(self, char: str) -> bool:
        """Handle transitions after a complete JSON value.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == ",":
            self.state = JSONState.AFTER_COMMA
            return True

        if char == "}":
            self.stack_depth -= 1
            if self.stack_depth == 0:
                self.state = JSONState.END
            else:
                self.state = JSONState.AFTER_VALUE
            return True

        self.state = JSONState.INVALID
        return False

    def _from_after_comma(self, char: str) -> bool:
        """Handle transitions after a comma between object members.

        Args:
            char: Character being consumed.

        Returns:
            ``True`` if the transition is valid, otherwise ``False``.
        """
        if char.isspace():
            return True

        if char == '"':
            self.key_buffer = ""
            self.state = JSONState.KEY_INSIDE
            return True

        self.state = JSONState.INVALID
        return False

    def feed_token(self, token: str) -> bool:
        """Consume a multi-character token one character at a time.

        Args:
            token: Token string to feed through the state machine.

        Returns:
            ``True`` if every character is valid, otherwise ``False``.
        """
        for char in token:
            if not self.feed_char(char):
                return False
        return True
