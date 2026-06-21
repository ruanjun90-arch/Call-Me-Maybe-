#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   io_utils.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/09 19:48:08 by junruan             #+#    #+#            #
#   Updated: 2026/06/21 19:42:36 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json
from pathlib import Path
from typing import Any


def load_json_file(path: Path) -> Any:
    """Load and parse a JSON file from disk.

    Args:
        path: Path to the JSON file to read.

    Returns:
        The parsed JSON content (could be dict, list, etc.).

    Raises:
        FileNotFoundError: If the file does not exist.
        json.decoder.JSONDecodeError: If the file contains invalid JSON.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError("Cannot find the file.")
    except json.decoder.JSONDecodeError:
        print(f"Error: File '{path}' contains invalid JSON.")
        raise


def load_vocabulary(
    path: Path
) -> tuple[int, dict[int, str], dict[str, list[int]]]:
    """Load a tokenizer vocabulary and build lookup tables.

    Args:
        path: Path to the vocabulary JSON file.

    Returns:
        A tuple containing the vocabulary size, an id-to-token mapping, and a
        first-character index used to narrow token candidates.

    Raises:
        FileNotFoundError: If the vocabulary file does not exist.
        json.decoder.JSONDecodeError: If the file contains invalid JSON.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            vocab = json.load(file)
            vocab_size = len(vocab)
            id_to_token = {
                token_id: token_str for token_str, token_id in vocab.items()
            }

        first_char_to_ids: dict[str, list[int]] = {}
        for token_id, token_str in id_to_token.items():
            if token_str:
                first = token_str[0]
                if first not in first_char_to_ids:
                    first_char_to_ids[first] = []
                first_char_to_ids[first].append(token_id)
        return vocab_size, id_to_token, first_char_to_ids

    except FileNotFoundError:
        raise FileNotFoundError("Cannot find the file.")
    except json.decoder.JSONDecodeError:
        print(f"Error: File '{path}' contains invalid JSON.")
        raise
