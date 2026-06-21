#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   io_utils.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/05/09 19:48:08 by junruan             #+#    #+#            #
#   Updated: 2026/06/21 14:14:51 by junruan            ###   ########.fr      #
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
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError("Cannot find the file.")
    except json.decoder.JSONDecodeError:
        print(f"Error: File '{path}' contains invalid JSON.")
        raise

