#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/06/24 22:08:09 by junruan            ###   ########.fr      #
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

    def _get_effective_chars(
        self,
        sm: JSONStateMachine,
        schema: SchemaGuide,
        buffer: str,
    ) -> set[str]:
        """Narrow first-character candidates using schema knowledge.

        Instead of using all characters allowed by the JSON state machine,
        intersect with what the schema actually permits to dramatically
        reduce the number of candidate tokens.

        Args:
            sm: Current JSON state machine.
            schema: Current schema guide.
            buffer: Buffered partial string or literal content.

        Returns:
            A narrowed set of valid first characters for candidate tokens.
        """
        sm_allowed = sm.allowed_chars()

        if schema.phase == SchemaPhase.DONE:
            return sm_allowed & (WHITESPACE | {"}"})

        state = sm.state

        if state in (
            JSONState.KEY_INSIDE,
            JSONState.STRING_VALUE_INSIDE,
        ):
            allowed = schema.allowed_string()
            if isinstance(allowed, list) and allowed:
                valid_next: set[str] = set()
                for val in allowed:
                    if val.startswith(buffer) and len(val) > len(buffer):
                        valid_next.add(val[len(buffer)])
                if buffer in allowed:
                    valid_next.add('"')
                return valid_next & sm_allowed
            return sm_allowed

        if state == JSONState.VALUE_START:
            if schema.phase == SchemaPhase.PARAM_KEY:
                return sm_allowed & (WHITESPACE | {"{"})
            allowed_lit = schema.allowed_literal()
            if allowed_lit:
                starts = {v[0] for v in allowed_lit}
                return sm_allowed & (WHITESPACE | starts)
            allowed_str = schema.allowed_string()
            if isinstance(allowed_str, list) and allowed_str:
                return sm_allowed & (WHITESPACE | {'"'})

        if state == JSONState.AFTER_VALUE:
            if schema.phase == SchemaPhase.DONE:
                return sm_allowed & (WHITESPACE | {"}"})
            if not schema.remaining_params:
                return sm_allowed & (WHITESPACE | {"}"})

        return sm_allowed

    def _check_token(
        self,
        token_str: str,
        sm: JSONStateMachine,
        schema: SchemaGuide,
        buffer: str,
    ) -> bool:
        """Combined JSON + schema check (mutates sm/schema in place).

        Args:
            token_str: Candidate token text.
            sm: JSON state machine (mutated during check).
            schema: Schema guide (mutated during check).
            buffer: Buffered partial content.

        Returns:
            ``True`` if valid, otherwise ``False``.
        """
        for index, char in enumerate(token_str):
            old_state = sm.state
            allowed = schema.allowed_string()
            allowed_literal = schema.allowed_literal()

            if schema.phase == SchemaPhase.DONE:
                if char not in WHITESPACE and char != "}":
                    return False

            if old_state == JSONState.VALUE_START:
                if schema.phase == SchemaPhase.PARAM_KEY:
                    if char != "{" and char not in WHITESPACE:
                        return False
                elif allowed_literal:
                    if (
                        char not in WHITESPACE
                        and not any(
                            value.startswith(char)
                            for value in allowed_literal
                        )
                    ):
                        return False
                elif isinstance(allowed, list) and allowed:
                    if char != '"' and char not in WHITESPACE:
                        return False

            if not sm.feed_char(char):
                return False
            new_state = sm.state

            if (
                old_state in (
                    JSONState.NUMBER_VALUE_INSIDE,
                    JSONState.BOOL_VALUE_INSIDE,
                )
                and new_state != old_state
            ):
                literal_value = sm.value_buffer
                if (
                    allowed_literal
                    and literal_value not in allowed_literal
                ):
                    return False
                try:
                    schema.feed(literal_value)
                except ValueError:
                    return False
                if (
                    schema.phase == SchemaPhase.DONE
                    and any(
                        rest_char not in WHITESPACE
                        and rest_char != "}"
                        for rest_char in token_str[index + 1:]
                    )
                ):
                    return False

            if old_state in (
                JSONState.KEY_INSIDE,
                JSONState.STRING_VALUE_INSIDE,
            ):
                if (
                    (old_state == JSONState.KEY_INSIDE)
                    and isinstance(allowed, list)
                    and not allowed
                    and char != '"'
                ):
                    return False
                if new_state == old_state:
                    buffer += char

                    if (
                        (old_state == JSONState.STRING_VALUE_INSIDE)
                        and isinstance(allowed, list)
                        and not allowed
                    ):
                        continue

                    if isinstance(allowed, list):
                        if not any(
                            value.startswith(buffer)
                            for value in allowed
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
                        schema.feed(buffer)
                    except ValueError:
                        return False
                    if (
                        schema.phase == SchemaPhase.DONE
                        and any(
                            rest_char not in WHITESPACE
                            and rest_char != "}"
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
            sm: Current ``JSONStateMachine``.
            schema: Current ``SchemaGuide`` instance.
            buffer: Accumulated token buffer used for prefix checks.

        Returns:
            A new logits list where invalid token positions are ``-inf``.
        """
        neg_inf = float('-inf')
        masked = [neg_inf] * len(logits)

        effective_chars = self._get_effective_chars(sm, schema, buffer)

        candidates: set[int] = set()
        for char in effective_chars:
            ids = self.first_char_to_ids.get(char)
            if ids is not None:
                candidates.update(ids)

        sm_snap = sm.save_state()
        schema_snap = schema.save_state()

        for token_id in candidates:
            token_str = self.id_to_token[token_id]

            if self._check_token(token_str, sm, schema, buffer):
                masked[token_id] = logits[token_id]

            sm.restore_state(sm_snap)
            schema.restore_state(schema_snap)

        return masked
