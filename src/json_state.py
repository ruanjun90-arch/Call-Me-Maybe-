#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_state.py                                        :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/14 22:49:28 by junruan             #+#    #+#            #
#   Updated: 2026/05/15 17:53:32 by junruan            ###   ########.fr      #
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
    VALUE_DONE = "value_done"
    AFTER_COMMA = "after_comma"
    END = "end"


# 全部 ASCII 可打印字符，排除 " 和 \
ALL_STRING_CHARS = set(chr(c) for c in range(32, 127)) - {'"', '\\'}
WHITESPACE = {" ", "\t", "\n"}
DIGITS = set("0123456789")


class JSONStateMachine:
    def __init__(self) -> None:
        self.state: JSONState = JSONState.START
        self.stack_depth: int = 0    # ← 栈深度在这里

    def allowed_chars(self) -> set[str]:
        if self.state == JSONState.START:
            return {"{"} | WHITESPACE
        if self.state == JSONState.OBJECT_AFTER_OPEN_BRACE:
            return {'"', "}"} | WHITESPACE
        if self.state == JSONState.KEY_INSIDE:
            return ALL_STRING_CHARS | {'"'}
        if self.state == JSONState.KEY_AFTER_CLOSE_QUOTE:
            return {":", "}"} | WHITESPACE
        if self.state == JSONState.EXPECT_VALUE:
            return {'"', '{'} | DIGITS | WHITESPACE
        if self.state == JSONState.STRING_VALUE_INSIDE:
            return ALL_STRING_CHARS | WHITESPACE
        if self.state == JSONState.NUMBER_VALUE_INSIDE:
            return DIGITS | WHITESPACE | {',', '"', "}"}
        if self.state == JSONState.VALUE_DONE:
            return {"}", ',', '"'} | WHITESPACE
        if self.state == JSONState.AFTER_COMMA:
            return WHITESPACE | {'"', "{"}
        if self.state == JSONState.END:
            return {"}"}

    def feed(self, char: str) -> None:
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

        elif self.state == JSONState.STRING_VALUE_INSIDE:
            if char == '"':
                self.state = JSONState.VALUE_DONE

        elif self.state == JSONState.NUMBER_VALUE_INSIDE:
            if char == '"':
                self.state = JSONState.VALUE_DONE
            elif char == "}":
                self.stack_depth -= 1
                if self.stack_depth == 0:
                    self.state = JSONState.END
                else:
                    self.state = JSONState.VALUE_DONE
            elif char == ",":
                self.state = JSONState.AFTER_COMMA

        elif self.state == JSONState.AFTER_COMMA:
            if char == '"':
                self.state = JSONState.KEY_INSIDE
            elif char == "{":
                self.stack_depth += 1
                self.state = JSONState.OBJECT_AFTER_OPEN_BRACE

        elif self.state == JSONState.VALUE_DONE:
            if char == ",":
                self.state = JSONState.AFTER_COMMA
            elif char == "}":
                self.stack_depth -= 1
                if self.stack_depth == 0:
                    self.state = JSONState.END
