#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/06/07 08:54:27 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json
from src.json_state import JSONState, JSONStateMachine, WHITESPACE
from src.schema_validator import SchemaGuide, SchemaPhase


class TokenFilter:
    """Token-level filter that masks logits for illegal or incompatible tokens.

    The filter uses a vocabulary JSON (token->id mapping) to map token ids
    back to strings and determine which tokens are valid given the current
    JSON parsing `sm` and schema guide.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        id_to_token: Mapping from token id to token string.
        first_char_to_ids: Mapping from first character to candidate ids.
    """
    def __init__(self, vocab_path: str) -> None:
        with open(vocab_path, "r", encoding="utf-8") as file:
            vocab = json.load(file)
            self.vocab_size = len(vocab)
            self.id_to_token = {
                token_id: token_str for token_str, token_id in vocab.items()
            }

        self.first_char_to_ids: dict[str, list[int]] = {}
        for token_id, token_str in self.id_to_token.items():
            if token_str:
                first = token_str[0]
                if first not in self.first_char_to_ids:
                    self.first_char_to_ids[first] = []
                self.first_char_to_ids[first].append(token_id)

    def is_token_legal(
        self,
        token_str: str,
        sm: JSONStateMachine
    ) -> bool:

        working = sm.copy()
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

        sm_working = sm.copy()
        schema_working = schema.copy()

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
                if old_state == JSONState.KEY_INSIDE and isinstance(allowed, list) and not allowed and char != '"':
                    return False
                if new_state == old_state:
                    buffer += char

                    if old_state == JSONState.STRING_VALUE_INSIDE and isinstance(allowed, list) and not allowed:
                        continue

                    if isinstance(allowed, list):

                        if not any(value.startswith(buffer) for value in allowed):
                            return False
                else:
                    if isinstance(allowed, list) and not (old_state == JSONState.STRING_VALUE_INSIDE and not allowed):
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
