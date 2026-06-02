#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   schema_validator.py                                  :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/02 08:22:54 by junruan             #+#    #+#            #
#   Updated: 2026/06/02 14:37:47 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum
from typing import Any, List, Dict


class SchemaPhase(Enum):
    NAME_KEY = "name_key"
    NAME_VALUE = "name_value"
    PARAMS_KEY = "params_key"
    PARAM_KEY = "param_key"
    PARAM_VALUE = "param_value"
    DONE = "done"


class SchemaGuide:
    def __init__(self, functions_def: List[Dict[str, Any]]):
        self.functions = functions_def
        self.phase = SchemaPhase.NAME_KEY
        self.chosen_function: dict[str, Any] | None = None

        self.remaining_params: list[str] = []
        self.current_key: str = ""

    def allowed_string(self) -> Any:
        if self.phase == SchemaPhase.NAME_KEY:
            return ["name"]
        elif self.phase == SchemaPhase.NAME_VALUE:
            return [f["name"] for f in self.functions]
        elif self.phase == SchemaPhase.PARAMS_KEY:
            return ["parameters"]
        elif self.phase == SchemaPhase.PARAM_KEY:
            return self.remaining_params
        elif self.phase == SchemaPhase.PARAM_VALUE:
            if self.chosen_function is None:
                return []
            params = self.chosen_function["parameters"]
            return params[self.current_key]["type"]
        elif self.phase == SchemaPhase.DONE:
            return []

    def feed(self, token_str: str) -> None:
        if self.phase != SchemaPhase.PARAM_VALUE:
            if token_str not in self.allowed_string():
                raise ValueError(
                    f"illegal value {token_str!r} in state {self.phase.value}"
                )

        if self.phase == SchemaPhase.NAME_KEY:
            self.phase = SchemaPhase.NAME_VALUE
        elif self.phase == SchemaPhase.NAME_VALUE:
            self.chosen_function = next(
                f for f in self.functions if f["name"] == token_str
            )
            if self.chosen_function is None:
                self.remaining_params = []
            else:
                self.remaining_params = list(
                    self.chosen_function["parameters"].keys()
                )
            self.phase = SchemaPhase.PARAMS_KEY
        elif self.phase == SchemaPhase.PARAMS_KEY:
            self.phase = SchemaPhase.PARAM_KEY
        elif self.phase == SchemaPhase.PARAM_KEY:
            self.current_key = token_str
            self.remaining_params.remove(token_str)
            self.phase = SchemaPhase.PARAM_VALUE
        elif self.phase == SchemaPhase.PARAM_VALUE:
            if self.remaining_params:
                self.phase = SchemaPhase.PARAM_KEY
            else:
                self.phase = SchemaPhase.DONE
