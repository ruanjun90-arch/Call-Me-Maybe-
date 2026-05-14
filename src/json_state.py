#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   json_state.py                                        :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/14 22:49:28 by junruan             #+#    #+#            #
#   Updated: 2026/05/14 22:58:52 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum


class JSONState(Enum):
    START = "start"
    OPEN_OBJECT = "open_object"
    NAME_KEY = "name_key"
    NAME_COLON = "name_colon"
    NAME_VALUE = "name_value"
    COMMA = "comma"
    PARAMETERS_KEY = "parameters_key"
    PARAMETERS_COLON = "parameters_colon"
    PARAMETERS_OBJECT = "parameters_object"
    END = "end"


class JSONStateMachine:
    def __init__(self) -> None:
        self.state = JSONState.START

    def allowed_fragments(self) -> list[str]:
        if self.state == JSONState.START:
            return ["{"]
        if self.state == JSONState.OPEN_OBJECT:
            return ['"name"']
        if self.state == JSONState.NAME_KEY:
            return [":"]
        if self.state == JSONState.NAME_COLON:
            return ['"fn_add_numbers"']
        if self.state == JSONState.NAME_VALUE:
            return [","]
        if self.state == JSONState.COMMA:
            return ['"parameters"']
        if self.state == JSONState.PARAMETERS_KEY:
            return [":"]
        if self.state == JSONState.PARAMETERS_COLON:
            return ["{}"]
        if self.state == JSONState.PARAMETERS_OBJECT:
            return ["}"]
        return []

    def advance(self, fragment: str) -> None:
        allowed = self.allowed_fragments()
        if fragment not in allowed:
            raise ValueError(
                f"Invalid fragment {fragment!r} for state {self.state.value}"
            )

        if self.state == JSONState.START:
            self.state = JSONState.OPEN_OBJECT
        elif self.state == JSONState.OPEN_OBJECT:
            self.state = JSONState.NAME_KEY
        elif self.state == JSONState.NAME_KEY:
            self.state = JSONState.NAME_COLON
        elif self.state == JSONState.NAME_COLON:
            self.state = JSONState.NAME_VALUE
        elif self.state == JSONState.NAME_VALUE:
            self.state = JSONState.COMMA
        elif self.state == JSONState.COMMA:
            self.state = JSONState.PARAMETERS_KEY
        elif self.state == JSONState.PARAMETERS_KEY:
            self.state = JSONState.PARAMETERS_COLON
        elif self.state == JSONState.PARAMETERS_COLON:
            self.state = JSONState.PARAMETERS_OBJECT
        elif self.state == JSONState.PARAMETERS_OBJECT:
            self.state = JSONState.END

    def is_done(self) -> bool:
        return self.state == JSONState.END
