#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: junruan <junruan@student.42.fr>              +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/02 08:22:44 by junruan             #+#    #+#            #
#   Updated: 2026/06/07 08:53:20 by junruan            ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import argparse
import json
from pathlib import Path
from typing import Protocol, Any

from llm_sdk import Small_LLM_Model  # type: ignore

from src.io_utils import load_json_file
from src.debug import DebugPrinter
from src.json_state import JSONState, JSONStateMachine
from src.schema_validator import SchemaGuide
from src.token_filter import TokenFilter


DEFAULT_TESTS_PATH = Path("data/input/function_calling_tests.json")
DEFAULT_FUNCTIONS_PATH = Path("data/input/functions_definition.json")
DEFAULT_OUTPUT_PATH = Path("data/output/function_calling_results.json")


class LLMProtocol(Protocol):
    """Protocol describing the minimal LLM interface used by this script.

    Implementations must provide encoding/decoding and logits extraction
    methods used by the token generation logic.
    """
    def encode(self, text: str) -> Any: ...

    def get_logits_from_input_ids(
        self, input_ids: list[int]
    ) -> list[float]: ...

    def decode(self, ids: list[int]) -> str: ...

    def get_path_to_vocab_file(self) -> str: ...


def build_prompt(
    functions_definition: list[dict[str, object]],
    user_prompt: str
) -> str:
    """Build the model prompt containing the available functions and user text.

    Args:
        functions_definition: List of function metadata dictionaries.
        user_prompt: The user's natural language request.

    Returns:
        A string prompt to send to the model.
    """
    functions_block = json.dumps(
        functions_definition,
        ensure_ascii=False,
        indent=2
    )
    return (
        "You are a precise function selection assistant.\n"
        "Choose exactly one tool from the list below to fulfill"
        "the user request.\n"
        "Respond or complete ONLY with a VALID raw JSON string "
        "without any identations.\n\n"
        f"Available functions:\n{functions_block}\n"
        f"User request: {user_prompt}\n"
        "Response:"
    )


def generate_json(
    model: LLMProtocol,
    token_filter: TokenFilter,
    schema: SchemaGuide,
    prompt: str,
    max_tokens: int = 200,
    debug: DebugPrinter | None = None,
) -> str:
    input_ids = model.encode(prompt)
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()[0]

    sm = JSONStateMachine()
    generated_ids: list[int] = []
    buffer: str = ""
    printer = debug or DebugPrinter(enabled=False)

    for _ in range(max_tokens):
        current_index = len(generated_ids) + 1
        logits = model.get_logits_from_input_ids(input_ids + generated_ids)
        allowed_chars = sm.allowed_chars()
        allowed_strings = schema.allowed_string()
        masked = token_filter.mask_invalid_tokens(
            logits,
            sm,
            schema,
            buffer
        )

        best_logit = max(masked)

        if best_logit == float("-inf"):
            printer.no_valid_token(
                sm_state=sm.state.value,
                schema_phase=schema.phase.value,
                buffer=buffer,
                allowed_chars=allowed_chars,
                allowed_strings=allowed_strings,
            )
            raise RuntimeError(
                f"No valid token available: "
                f"sm={sm.state.value}, "
                f"schema={schema.phase.value}, "
                f"buffer={buffer!r}"
            )

        next_id = masked.index(best_logit)
        token_str = token_filter.id_to_token[next_id]
        printer.step(
            token_index=current_index,
            token=token_str,
            sm_state=sm.state.value,
            schema_phase=schema.phase.value,
            buffer=buffer,
        )
        printer.token("sm", token_str, valid=True, matched=True)

        for char in token_str:
            old_state = sm.state
            if not sm.feed_char(char):
                printer.match(
                    source="sm",
                    expected=allowed_chars,
                    actual=char,
                    state=old_state.value,
                )
                raise ValueError(
                    f"illegal value {char!r} in state {old_state.value}"
                )
            new_state = sm.state

            if old_state in (
                JSONState.KEY_INSIDE,
                JSONState.STRING_VALUE_INSIDE
            ):
                if new_state == old_state:
                    buffer += char
                else:
                    printer.token("schema", buffer, valid=True, matched=True)
                    try:
                        schema.feed(buffer)
                    except ValueError:
                        printer.match(
                            source="schema",
                            expected=allowed_strings,
                            actual=buffer,
                            state=schema.phase.value,
                        )
                        raise
                    buffer = ""

            if (
                old_state == JSONState.VALUE_START
                and new_state == JSONState.NUMBER_VALUE_INSIDE
            ):
                buffer += char

            elif old_state == JSONState.NUMBER_VALUE_INSIDE:
                if new_state == old_state:
                    buffer += char
                else:
                    printer.token("schema", buffer, valid=True, matched=True)
                    try:
                        schema.feed(buffer)
                    except ValueError:
                        printer.match(
                            source="schema",
                            expected=allowed_strings,
                            actual=buffer,
                            state=schema.phase.value,
                        )
                        raise
                    buffer = ""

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
    debug: DebugPrinter | None = None,
) -> dict[str, str]:
    """Run generation for a single user prompt and return structured result.

    Args:
        model: The concrete model instance to use.
        token_filter: TokenFilter for token masking.
        functions_definition: List of function metadata.
        prompt: The user prompt string.
        max_tokens: Maximum tokens to generate.

    Returns:
        A dict with keys `prompt` and `result` giving the input and the
        generated JSON string respectively.
    """
    full_prompt = build_prompt(functions_definition, prompt)
    schema = SchemaGuide(functions_definition)
    result = generate_json(
        model,
        token_filter,
        schema,
        full_prompt,
        max_tokens=max_tokens,
        debug=debug,
    )
    result_dict = json.loads(result)
    return {
        "prompt": prompt,
        "name": result_dict["name"],
        "parameters": result_dict["parameters"]
    }


def main() -> None:
    """CLI entrypoint for running function-calling tests or a single prompt.

    Parses CLI arguments, loads the model and vocabulary, runs generation,
    and writes results to the configured output file.
    """
    parser = argparse.ArgumentParser(
        description="Run the function-calling JSON generator."
    )
    parser.add_argument(
        "--prompt",
        help="Run one prompt instead of the full test set.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_TESTS_PATH,
        help="Path to the prompt test file.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS_PATH,
        help="Path to the function definitions file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to the output file.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200,
        help="Maximum number of generated tokens per sample.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print colored token and schema debugging output.",
    )
    args = parser.parse_args()

    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()
    token_filter = TokenFilter(vocab_path)
    functions_definition = load_json_file(args.functions_definition)
    debug = DebugPrinter(enabled=args.debug)

    if args.prompt is not None:
        payload = run_single_prompt(
            model,
            token_filter,
            functions_definition,
            args.prompt,
            args.max_tokens,
            debug=debug,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    tests = load_json_file(args.input)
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
                debug=debug,
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
