#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/06/03 23:19:03 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json
from src.json_state import JSONState, JSONStateMachine, WHITESPACE
from src.schema_validator import SchemaGuide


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
        """Check whether `token_str` can be legally consumed by `state_machine`

        This method temporarily advances the provided state machine to
        validate the token and restores the machine state afterwards.

        Args:
            token_str: The candidate token string to validate.
            state_machine: The `JSONStateMachine` instance used for checks.

        Returns:
            True if the token can be legally consumed; False otherwise.
        """
        saved_state = sm.state
        saved_depth = sm.stack_depth

        try:
            for char in token_str:
                sm.feed(char)
            return True
        except ValueError:
            return False
        finally:
            sm.state = saved_state
            sm.stack_depth = saved_depth

    def is_schema_compatible(
        self,
        token_str: str,
        sm: JSONStateMachine,
        schema: SchemaGuide,
        buffer: str
    ) -> bool:
        """Determine whether a token is compatible with the current schema.

        The function examines the current JSON state and consults the
        `SchemaGuide` to decide if `token_str` (or its prefix together with
        `buffer`) is allowed.

        Args:
            token_str: Candidate token string.
            sm: The `JSONStateMachine` reflecting parser state.
            schema: The `SchemaGuide` describing allowed schema tokens.
            buffer: Current accumulated token buffer (prefix seen so far).

        Returns:
            True if the token is compatible with the schema; False otherwise.
        """
        saved_state = sm.state
        saved_depth = sm.stack_depth

        try:
            for char in token_str:
                old_state = sm.state

                if old_state == JSONState.EXPECT_VALUE:
                    allowed = schema.allowed_string()

                    if isinstance(allowed, list) and allowed:
                        if char != '"' and char not in WHITESPACE:
                            return False

                sm.feed(char)
                new_state = sm.state

                if old_state in (
                    JSONState.KEY_INSIDE,
                    JSONState.STRING_VALUE_INSIDE
                ):
                    allowed = schema.allowed_string()

                    if new_state == old_state:
                        buffer += char

                        if isinstance(allowed, list):
                            return any(
                                value.startswith(buffer)
                                for value in allowed
                            )
                    else:
                        if isinstance(allowed, list):
                            if buffer == "":
                                return False
                            if buffer not in allowed:
                                return False

            return True

        finally:
            sm.state = saved_state
            sm.stack_depth = saved_depth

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
