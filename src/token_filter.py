#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   token_filter.py                                      :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/16 11:05:40 by junruan             #+#    #+#            #
#   Updated: 2026/05/16 14:48:57 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json
from copy import deepcopy
from src.json_state import JSONStateMachine


class TokenFilter:
    def __init__(self, vocab_path: str) -> None:
        with open(vocab_path, "r", encoding="utf-8") as file:
            vocab = json.load(file)
            self.vocab_size = len(vocab)
            self.id_to_token = {
                token_id: token_str for token_str, token_id in vocab.items()
            }

    def is_token_legal(
        self,
        token_str: str,
        state_machine: JSONStateMachine
    ) -> bool:
        ...

    def filter(
        self,
        logits: list[float],
        state_machine: JSONStateMachine
    ) -> list[float]:
        ...
