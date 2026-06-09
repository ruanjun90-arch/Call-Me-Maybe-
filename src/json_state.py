#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_state.py                                        :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/14 22:49:28 by junruan             #+#    #+#            #
#   Updated: 2026/06/07 08:57:43 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum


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


# 全部 ASCII 可打印字符，排除 " 和 \
ALL_STRING_CHARS = set(chr(c) for c in range(32, 127)) - {'"', '\\'}
WHITESPACE = {" ", "\t", "\n"}
DIGITS = set("0123456789")


class JSONStateMachine:
    def __init__(self) -> None:
        self.state: JSONState = JSONState.START
        self.stack_depth: int = 0
        self.key_buffer: str = ""
        self.value_buffer: str = ""
        self.in_string_escape: bool = False
        self.bool_target: str | None = None
        self.bool_index: int = 0

    def allowed_chars(self) -> set[str]:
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
            return ALL_STRING_CHARS | {'"', '\\'}
        if self.state == JSONState.NUMBER_VALUE_INSIDE:
            return DIGITS | WHITESPACE | {",", "}", ".", "e", "E", "+", "-"}
        if self.state == JSONState.BOOL_VALUE_INSIDE:
            if self.bool_target is not None and self.bool_index < len(self.bool_target):
                return {self.bool_target[self.bool_index]}
            return set()
        if self.state == JSONState.AFTER_VALUE:
            return {"}", ","} | WHITESPACE
        if self.state == JSONState.AFTER_COMMA:
            return WHITESPACE | {'"'}
        if self.state == JSONState.END:
            return WHITESPACE
        return set()

    def copy(self) -> "JSONStateMachine":
        duplicate = JSONStateMachine()
        duplicate.state = self.state
        duplicate.stack_depth = self.stack_depth
        duplicate.key_buffer = self.key_buffer
        duplicate.value_buffer = self.value_buffer
        duplicate.in_string_escape = self.in_string_escape
        duplicate.bool_target = self.bool_target
        duplicate.bool_index = self.bool_index
        return duplicate

    def feed_char(self, char: str) -> bool:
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
        return self._from_after_lbrace(char)

    def _from_start(self, char: str) -> bool:
        if char.isspace():
            return True

        if char == "{":
            self.stack_depth = 1
            self.state = JSONState.AFTER_LBRACE
            return True

        self.state = JSONState.INVALID
        return False

    def _from_after_lbrace(self, char: str) -> bool:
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
        if char == '"':
            self.state = JSONState.AFTER_KEY
            return True

        self.key_buffer += char
        return True

    def _from_after_key(self, char: str) -> bool:
        if char.isspace():
            return True

        if char == ":":
            self.state = JSONState.VALUE_START
            return True

        self.state = JSONState.INVALID
        return False

    def _from_value_start(self, char: str) -> bool:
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
        if char.isspace():
            return True

        if char == '"':
            self.key_buffer = ""
            self.state = JSONState.KEY_INSIDE
            return True

        self.state = JSONState.INVALID
        return False

    def feed_token(self, token: str) -> bool:
        for char in token:
            if not self.feed_char(char):
                return False
        return True
