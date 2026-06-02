#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/02 08:22:44 by junruan             #+#    #+#            #
#   Updated: 2026/06/02 08:22:45 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import argparse
import json
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.io_utils import load_json_file
from src.json_state import JSONState, JSONStateMachine
from src.token_filter import TokenFilter


DEFAULT_TESTS_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")


def build_prompt(functions_definition: list[dict[str, object]], user_prompt: str) -> str:
    functions_block = json.dumps(functions_definition, ensure_ascii=False, indent=2)
    return (
        "You are a function-calling assistant. "
        "Choose the best function from the list below and return only valid JSON.\n\n"
        f"Available functions:\n{functions_block}\n\n"
        f"User request: {user_prompt}\n"
        "Return only the JSON object."
    )


def generate_json(model, token_filter, prompt: str, max_tokens: int = 200) -> str:
    input_ids = model.encode(prompt)
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()[0]

    sm = JSONStateMachine()
    generated_ids: list[int] = []

    for _ in range(max_tokens):
        logits = model.get_logits_from_input_ids(input_ids + generated_ids)
        masked = token_filter.mask_invalid_tokens(logits, sm)

        next_id = masked.index(max(masked))
        token_str = token_filter.id_to_token[next_id]

        for char in token_str:
            sm.feed(char)

        generated_ids.append(next_id)

        if sm.state == JSONState.END:
            break

    return model.decode(generated_ids)


def run_single_prompt(
    model: Small_LLM_Model,
    token_filter: TokenFilter,
    functions_definition: list[dict[str, object]],
    prompt: str,
    max_tokens: int,
) -> dict[str, str]:
    full_prompt = build_prompt(functions_definition, prompt)
    result = generate_json(model, token_filter, full_prompt, max_tokens=max_tokens)
    return {"prompt": prompt, "result": result}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the function-calling JSON generator."
    )
    parser.add_argument(
        "--prompt",
        help="Run one prompt instead of the full test set.",
    )
    parser.add_argument(
        "--tests",
        type=Path,
        default=DEFAULT_TESTS_PATH,
        help="Path to the prompt test file.",
    )
    parser.add_argument(
        "--functions",
        type=Path,
        default=DEFAULT_FUNCTIONS_PATH,
        help="Path to the function definitions file.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum number of generated tokens per sample.",
    )
    args = parser.parse_args()

    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()
    token_filter = TokenFilter(vocab_path)
    functions_definition = load_json_file(args.functions)

    if args.prompt is not None:
        payload = run_single_prompt(
            model,
            token_filter,
            functions_definition,
            args.prompt,
            args.max_tokens,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    tests = load_json_file(args.tests)
    results: list[dict[str, str]] = []
    for item in tests:
        prompt = item["prompt"]
        results.append(
            run_single_prompt(
                model,
                token_filter,
                functions_definition,
                prompt,
                args.max_tokens,
            )
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
