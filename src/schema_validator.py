#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   schema_validator.py                                  :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/02 08:22:54 by junruan             #+#    #+#            #
#   Updated: 2026/06/24 22:09:16 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from enum import Enum
from typing import Any
from pydantic import BaseModel, ConfigDict


class SchemaPhase(Enum):
    NAME_KEY = "name_key"
    NAME_VALUE = "name_value"
    PARAMS_KEY = "params_key"
    PARAM_KEY = "param_key"
    PARAM_VALUE = "param_value"
    DONE = "done"


class SchemaGuide(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: list[dict[str, Any]]
    phase: SchemaPhase = SchemaPhase.NAME_KEY
    chosen_function: dict[str, Any] | None = None

    remaining_params: list[str] = []
    current_key: str = ""

    def clone(self) -> "SchemaGuide":
        """Return a deep copy of the current schema guide.

        Returns:
            A cloned ``SchemaGuide`` instance with independent mutable state.
        """
        return self.model_copy(deep=True)

    def save_state(self) -> tuple[
        SchemaPhase, dict[str, Any] | None, list[str], str
    ]:
        """Snapshot mutable fields for fast save/restore.

        Returns:
            A tuple of all mutable state fields.
        """
        return (
            self.phase,
            self.chosen_function,
            list(self.remaining_params),
            self.current_key,
        )

    def restore_state(self, snapshot: tuple[
        SchemaPhase, dict[str, Any] | None, list[str], str
    ]) -> None:
        """Restore mutable fields from a snapshot.

        Args:
            snapshot: A tuple previously returned by ``save_state``.
        """
        (
            self.phase,
            self.chosen_function,
            self.remaining_params,
            self.current_key,
        ) = snapshot

    def allowed_string(self) -> Any:
        """Return allowed string tokens for the current schema phase.

        Returns:
            A list of allowed strings for the current phase, or an empty list
            when no constrained string values are expected.
        """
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
            if params[self.current_key]["type"] == "number":
                return []
            elif params[self.current_key]["type"] == "string":
                enum_values = params[self.current_key].get("enum")
                if isinstance(enum_values, list):
                    return [str(v) for v in enum_values]
                return []
            elif params[self.current_key]["type"] == "boolean":
                return []
            elif params[self.current_key]["type"] == "integer":
                return []
            elif params[self.current_key]["type"] == "array":
                return []
        elif self.phase == SchemaPhase.DONE:
            return []

    def allowed_literal(self) -> list[str]:
        """Return allowed non-string JSON literal values for the phase.

        Returns:
            A list of allowed literal spellings such as ``"true"`` or
            integer enum values represented as strings.
        """
        if self.phase != SchemaPhase.PARAM_VALUE:
            return []
        if self.chosen_function is None:
            return []

        params = self.chosen_function["parameters"]
        if self.current_key not in params:
            return []

        param = params[self.current_key]
        param_type = param.get("type")

        if param_type == "boolean":
            return ["true", "false"]

        if param_type == "integer":
            enum_values = param.get("enum")
            if isinstance(enum_values, list):
                integer_values: list[str] = []
                for value in enum_values:
                    if isinstance(value, int) and not isinstance(value, bool):
                        integer_values.append(str(value))
                return integer_values

        return []

    def feed(self, token_str: str) -> None:
        """Consume a token string and advance the schema phase.

        Args:
            token_str: The token string emitted by the generator (without
                surrounding quotes when appropriate).

        Raises:
            ValueError: If the token is invalid for the current schema phase.
        """
        if self.phase != SchemaPhase.PARAM_VALUE:
            if token_str not in self.allowed_string():
                raise ValueError(
                    f"illegal value {token_str!r} in state {self.phase.value}"
                )

        if self.phase == SchemaPhase.NAME_KEY:
            self.phase = SchemaPhase.NAME_VALUE
        elif self.phase == SchemaPhase.NAME_VALUE:
            self.chosen_function = next(
                (f for f in self.functions if f["name"] == token_str),
                None,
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
