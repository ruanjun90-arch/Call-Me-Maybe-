#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_state.py                                        :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/14 22:49:28 by junruan             #+#    #+#            #
#   Updated: 2026/06/03 19:10:02 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum


class JSONState(Enum):
    START = "start"
    OBJECT_AFTER_OPEN_BRACE = "object_after_open_brace"
    KEY_INSIDE = "key_inside"
    KEY_AFTER_CLOSE_QUOTE = "key_after_close_quote"
    EXPECT_VALUE = "expect_value"
    STRING_VALUE_INSIDE = "string_value_inside"
    NUMBER_VALUE_INSIDE = "number_value_inside"
    BOOL_AFTER_T = "bool_after_t"
    BOOL_AFTER_TR = "bool_after_tr"
    BOOL_AFTER_TRU = "bool_after_tru"
    BOOL_AFTER_F = "bool_after_f"
    BOOL_AFTER_FA = "bool_after_fa"
    BOOL_AFTER_FAL = "bool_after_fal"
    BOOL_AFTER_FALS = "bool_after_fals"
    VALUE_DONE = "value_done"
    AFTER_COMMA = "after_comma"
    END = "end"


# 全部 ASCII 可打印字符，排除 " 和 \
ALL_STRING_CHARS = set(chr(c) for c in range(32, 127)) - {'"', '\\'}
WHITESPACE = {" ", "\t", "\n"}
DIGITS = set("0123456789")


class JSONStateMachine:
    """A simple state machine for validating a constrained subset of JSON.

    This state machine tracks parsing states for a limited JSON grammar used
    by the project to validate streaming token input. It exposes methods to
    query allowed characters in the current state and to feed characters to
    advance the state.

    Attributes:
        state: Current `JSONState` of the machine.
        stack_depth: Nesting depth of open JSON objects.
    """
    def __init__(self) -> None:
        self.state: JSONState = JSONState.START
        self.stack_depth: int = 0

    def allowed_chars(self) -> set[str]:
        """Return the set of characters allowed in the current state.

        Returns:
            A set of single-character strings that are valid next inputs for
            the current machine state.
        """
        if self.state == JSONState.START:
            return {"{"} | WHITESPACE
        if self.state == JSONState.OBJECT_AFTER_OPEN_BRACE:
            return {'"', "}"} | WHITESPACE
        if self.state == JSONState.KEY_INSIDE:
            return ALL_STRING_CHARS | {'"'}
        if self.state == JSONState.KEY_AFTER_CLOSE_QUOTE:
            return {":"} | WHITESPACE
        if self.state == JSONState.EXPECT_VALUE:
            return {'"', '{', "t", "f"} | DIGITS | WHITESPACE
        if self.state == JSONState.BOOL_AFTER_T:
            return {"r"}
        if self.state == JSONState.BOOL_AFTER_TR:
            return {"u"}
        if self.state == JSONState.BOOL_AFTER_TRU:
            return {"e"}
        if self.state == JSONState.BOOL_AFTER_F:
            return {"a"}
        if self.state == JSONState.BOOL_AFTER_FA:
            return {"l"}
        if self.state == JSONState.BOOL_AFTER_FAL:
            return {"s"}
        if self.state == JSONState.BOOL_AFTER_FALS:
            return {"e"}
        if self.state == JSONState.STRING_VALUE_INSIDE:
            return ALL_STRING_CHARS | {'"'}
        if self.state == JSONState.NUMBER_VALUE_INSIDE:
            return DIGITS | WHITESPACE | {',', "}", "."}
        if self.state == JSONState.VALUE_DONE:
            return {"}", ','} | WHITESPACE
        if self.state == JSONState.AFTER_COMMA:
            return WHITESPACE | {'"'}
        if self.state == JSONState.END:
            return {"}"}
        return set()

    def feed(self, char: str) -> None:
        """Advance the state machine by consuming a single character.

        Args:
            char: A single-character string to consume.

        Raises:
            ValueError: If the provided character is not allowed in the
                current state.
        """
        if char not in self.allowed_chars():
            raise ValueError(
                f"illegal value {char!r} in state {self.state.value}"
            )

        if self.state == JSONState.START:
            if char == "{":
                self.state = JSONState.OBJECT_AFTER_OPEN_BRACE
                self.stack_depth += 1

        elif self.state == JSONState.OBJECT_AFTER_OPEN_BRACE:
            if char == '"':
                self.state = JSONState.KEY_INSIDE
            elif char == "}":
                self.stack_depth -= 1
                if self.stack_depth == 0:
                    self.state = JSONState.END
                else:
                    self.state = JSONState.VALUE_DONE

        elif self.state == JSONState.KEY_INSIDE:
            if char == '"':
                self.state = JSONState.KEY_AFTER_CLOSE_QUOTE

        elif self.state == JSONState.KEY_AFTER_CLOSE_QUOTE:
            if char == ":":
                self.state = JSONState.EXPECT_VALUE

        elif self.state == JSONState.EXPECT_VALUE:
            if char == '"':
                self.state = JSONState.STRING_VALUE_INSIDE
            elif char in DIGITS:
                self.state = JSONState.NUMBER_VALUE_INSIDE
            elif char == "{":
                self.stack_depth += 1
                self.state = JSONState.OBJECT_AFTER_OPEN_BRACE
            elif char == "t":
                self.state = JSONState.BOOL_AFTER_T
            elif char == "f":
                self.state = JSONState.BOOL_AFTER_F

        elif self.state == JSONState.BOOL_AFTER_T:
            if char == "r":
                self.state = JSONState.BOOL_AFTER_TR

        elif self.state == JSONState.BOOL_AFTER_TR:
            if char == "u":
                self.state = JSONState.BOOL_AFTER_TRU

        elif self.state == JSONState.BOOL_AFTER_TRU:
            if char == "e":
                self.state = JSONState.VALUE_DONE

        elif self.state == JSONState.BOOL_AFTER_F:
            if char == "a":
                self.state = JSONState.BOOL_AFTER_FA

        elif self.state == JSONState.BOOL_AFTER_FA:
            if char == "l":
                self.state = JSONState.BOOL_AFTER_FAL

        elif self.state == JSONState.BOOL_AFTER_FAL:
            if char == "s":
                self.state = JSONState.BOOL_AFTER_FALS

        elif self.state == JSONState.BOOL_AFTER_FALS:
            if char == "e":
                self.state = JSONState.VALUE_DONE

        elif self.state == JSONState.STRING_VALUE_INSIDE:
            if char == '"':
                self.state = JSONState.VALUE_DONE

        elif self.state == JSONState.NUMBER_VALUE_INSIDE:
            if char == "}":
                self.stack_depth -= 1
                if self.stack_depth == 0:
                    self.state = JSONState.END
                else:
                    self.state = JSONState.VALUE_DONE
            elif char == ",":
                self.state = JSONState.AFTER_COMMA
            elif char == ".":
                self.state = JSONState.NUMBER_VALUE_INSIDE

        elif self.state == JSONState.AFTER_COMMA:
            if char == '"':
                self.state = JSONState.KEY_INSIDE

        elif self.state == JSONState.VALUE_DONE:
            if char == ",":
                self.state = JSONState.AFTER_COMMA
            elif char == "}":
                self.stack_depth -= 1
                if self.stack_depth == 0:
                    self.state = JSONState.END
