#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/06/21 21:15:22 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

from pydantic import BaseModel, ConfigDict

from src.json_state import JSONState, JSONStateMachine, WHITESPACE
from src.schema_validator import SchemaGuide, SchemaPhase


class TokenFilter(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab_size: int
    id_to_token: dict[int, str]
    first_char_to_ids: dict[str, list[int]]

    def is_token_legal(
        self,
        token_str: str,
        sm: JSONStateMachine
    ) -> bool:
        """Check whether a token keeps the JSON state machine valid.

        Args:
            token_str: Candidate token text from the vocabulary.
            sm: Current JSON state machine.

        Returns:
            ``True`` if every character in the token is legal, otherwise
            ``False``.
        """
        working = sm.model_copy(deep=True)
        for char in token_str:
            if not working.feed_char(char):
                return False
        return True

    def is_schema_compatible(
        self,
        token_str: str,
        sm: JSONStateMachine,
        schema: SchemaGuide,
        buffer: str
    ) -> bool:
        """Check whether a token is semantically compatible with the schema.

        Args:
            token_str: Candidate token text from the vocabulary.
            sm: Current JSON state machine.
            schema: Current schema guide.
            buffer: Buffered partial string or literal content.

        Returns:
            ``True`` if the token can be consumed without violating schema
            expectations, otherwise ``False``.
        """
        sm_working = sm.model_copy(deep=True)
        schema_working = schema.model_copy()
        schema_working.remaining_params = list(schema.remaining_params)

        for index, char in enumerate(token_str):
            old_state = sm_working.state
            allowed = schema_working.allowed_string()
            allowed_literal = schema_working.allowed_literal()

            if schema_working.phase == SchemaPhase.DONE:
                if char not in WHITESPACE and char != "}":
                    return False

            if old_state == JSONState.VALUE_START:
                if schema_working.phase == SchemaPhase.PARAM_KEY:
                    if char != "{" and char not in WHITESPACE:
                        return False
                elif allowed_literal:
                    if (
                        char not in WHITESPACE
                        and not any(value.startswith(char) for value in allowed_literal)
                    ):
                        return False
                elif isinstance(allowed, list) and allowed:
                    if char != '"' and char not in WHITESPACE:
                        return False

            if not sm_working.feed_char(char):
                return False
            new_state = sm_working.state

            if (
                old_state in (
                    JSONState.NUMBER_VALUE_INSIDE,
                    JSONState.BOOL_VALUE_INSIDE
                )
                and new_state != old_state
            ):
                literal_value = sm_working.value_buffer
                if allowed_literal and literal_value not in allowed_literal:
                    return False
                try:
                    schema_working.feed(literal_value)
                except ValueError:
                    return False
                if (
                    schema_working.phase == SchemaPhase.DONE
                    and any(
                        rest_char not in WHITESPACE and rest_char != "}"
                        for rest_char in token_str[index + 1:]
                    )
                ):
                    return False

            if old_state in (
                JSONState.KEY_INSIDE,
                JSONState.STRING_VALUE_INSIDE
            ):
                if (
                    (old_state == JSONState.KEY_INSIDE)
                    and isinstance(allowed, list)
                    and not allowed and char != '"'
                ):
                    return False
                if new_state == old_state:
                    buffer += char

                    if (
                        (old_state == JSONState.STRING_VALUE_INSIDE)
                        and isinstance(allowed, list) and not allowed
                    ):
                        continue

                    if isinstance(allowed, list):
                        if not any(
                            value.startswith(buffer) for value in allowed
                        ):
                            return False
                else:
                    is_free_string = (
                        old_state == JSONState.STRING_VALUE_INSIDE
                        and not allowed
                    )
                    if isinstance(allowed, list) and not is_free_string:
                        if buffer == "":
                            return False
                        if buffer not in allowed:
                            return False
                    try:
                        schema_working.feed(buffer)
                    except ValueError:
                        return False
                    if (
                        schema_working.phase == SchemaPhase.DONE
                        and any(
                            rest_char not in WHITESPACE and rest_char != "}"
                            for rest_char in token_str[index + 1:]
                        )
                    ):
                        return False

        return True

    def mask_invalid_tokens(
        self,
        logits: list[float],
        sm: JSONStateMachine,
        schema: SchemaGuide,
        buffer: str,
    ) -> list[float]:
        """Mask logits for tokens that are invalid given current state/schema.

        Args:
            logits: List of raw logits indexed by token id.
            sm: Current `JSONStateMachine`.
            schema: Current `SchemaGuide` instance.
            buffer: Accumulated token buffer used for prefix checks.

        Returns:
            A new logits list where invalid token positions are `-inf`.
        """
        masked = [float('-inf')] * len(logits)

        allowed_chars = sm.allowed_chars()
        candidates: list[int] = []
        for char in allowed_chars:
            ids = self.first_char_to_ids.get(char, [])
            for x in ids:
                candidates.append(x)

        for token_id in candidates:
            token_str = self.id_to_token[token_id]

            if not self.is_token_legal(token_str, sm):
                continue
            if not self.is_schema_compatible(token_str, sm, schema, buffer):
                continue

            masked[token_id] = logits[token_id]

        return masked
