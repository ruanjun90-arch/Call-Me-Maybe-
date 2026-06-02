#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/06/02 07:41:46 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json
from src.json_state import JSONStateMachine


class TokenFilter:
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
        state_machine: JSONStateMachine
    ) -> bool:
        saved_state = state_machine.state
        saved_depth = state_machine.stack_depth

        try:
            for char in token_str:
                state_machine.feed(char)
            return True
        except ValueError:
            return False
        finally:
            state_machine.state = saved_state
            state_machine.stack_depth = saved_depth

    def mask_invalid_tokens(
        self,
        logits: list[float],
        state_machine: JSONStateMachine
    ) -> list[float]:
        masked = [float('-inf')] * len(logits)

        allowed_chars = state_machine.allowed_chars()
        candidates: list[int] = []
        for char in allowed_chars:
            ids = self.first_char_to_ids.get(char, [])
            for x in ids:
                candidates.append(x)

        for token_id in candidates:
            if self.is_token_legal(
                self.id_to_token[token_id], state_machine
            ):
                masked[token_id] = logits[token_id]

        return masked
