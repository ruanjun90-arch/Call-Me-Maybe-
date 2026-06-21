*This project has been created as part of the 42 curriculum by juruan.*

# Call Me Maybe

## Description

`Call Me Maybe` is a constrained function-calling project: given a natural
language request and a list of callable functions, the program must generate
exactly one valid JSON object describing the selected function and its
arguments.

The goal is not only to get a plausible answer from a language model, but to
force the output to stay inside a strict contract. In other words, the model
is allowed to be creative only inside a very small box. If raw LLM generation
is an improv actor, this project is the stage manager holding a clipboard and
blocking every exit that is not valid JSON.

At runtime, the program:

1. Builds a prompt containing the available functions and the user request.
2. Queries a local causal LLM for next-token logits.
3. Filters candidate tokens through a JSON state machine.
4. Filters the remaining candidates through a schema-aware validator.
5. Greedily selects the highest-logit valid token.
6. Stops when a complete JSON object has been produced.

## Instructions

### Prerequisites

- Python `>=3.11`
- `uv`
- Enough disk space and network access for the first Hugging Face model
  download

### Installation

```bash
make install
make sync
```

`make install` creates the virtual environment, and `make sync` installs the
project dependencies declared in `pyproject.toml`.

### Execution

Run the bundled evaluation set:

```bash
make run
```

Run a single prompt:

```bash
make run ARGS="--prompt \"What is the sum of 2 and 3?\""
```

Run with debug traces:

```bash
make run-debug ARGS=" --prompt \"Greet shrek\""
```

Run the linter and type checker:

```bash
make lint
```

### CLI options

The entrypoint is `python -m src` and supports:

- `--prompt`: run one prompt instead of the full test set
- `--input`: path to the prompts JSON file
- `--functions_definition`: path to the function schema JSON file
- `--output`: path to the output JSON file
- `--max-tokens`: generation cap per sample
- `--debug`: enable token-by-token debug logs

## Algorithm Explanation

### 1. Prompt construction

The generator starts in `src/__main__.py` by serializing the available
function definitions and embedding them into a strict instruction prompt. The
prompt tells the model to output one compact JSON object with the shape:

```json
{"name": "<function_name>", "parameters": {...}}
```

### 2. Constrained decoding loop

For each decoding step:

1. The model scores the next token.
2. `TokenFilter.mask_invalid_tokens()` removes every token that would break the
   JSON syntax or the function schema.
3. The decoder picks the valid token with the highest logit.
4. The JSON state machine and schema tracker are advanced accordingly.

This is greedy constrained decoding, not beam search or sampling. The design
choice is deliberate: the project values structural correctness and
deterministic behavior more than stylistic diversity.

### 3. JSON state machine

`src/json_state.py` implements `JSONStateMachine`, which acts as the syntax
gatekeeper. It tracks states such as:

- object start and end
- key parsing
- value parsing
- numeric literals
- boolean literals
- commas and separators

Only characters valid for the current state are accepted. This prevents the
model from producing malformed JSON such as missing braces, missing quotes, or
illegal transitions.

### 4. Schema guide

`src/schema_validator.py` implements `SchemaGuide`, which enforces semantic
correctness on top of JSON syntax. It controls:

- the required top-level key order (`name` then `parameters`)
- the set of valid function names
- the remaining parameter names for the chosen function
- the allowed literal values for constrained parameter types

This is the second bouncer at the club door: valid JSON alone is not enough if
the model tries to invent a function name or smuggle in the wrong parameter.

### 5. Token-level filtering

`src/token_filter.py` performs the main pruning work:

- it narrows candidates by first character
- it simulates the JSON state machine on a cloned state
- it simulates the schema guide on a cloned semantic state
- it rejects tokens whose prefixes are incompatible with the remaining allowed
  strings or literals

Because the filtering is performed before token selection, invalid continuations
never get generated in the first place.

## Design Decisions

### Deterministic greedy decoding

The implementation uses greedy selection after masking invalid candidates. This
improves reproducibility and simplifies debugging. When something goes wrong,
you can inspect one exact token path instead of chasing randomness like a cat
chasing five laser pointers at once.

### Split syntax and semantics

The project separates concerns:

- `JSONStateMachine` handles syntax
- `SchemaGuide` handles semantic validity
- `TokenFilter` combines both during decoding

This keeps the implementation easier to reason about and easier to debug than
burying all logic inside one giant conditional monster.

### Prefix-aware validation

The decoder validates partial strings, not only complete values. That matters
because BPE tokens can contain multiple characters. A token may be acceptable
at its first character but illegal by the end, so the code simulates the full
token before accepting it.

### Local SDK wrapper

`llm_sdk/` wraps the Hugging Face model and tokenizer behind a small interface.
This keeps the constrained-decoding code independent from lower-level loading
details and makes the core algorithm easier to test mentally and maintain.

## Performance Analysis

This repository does not currently include a formal benchmark report, so the
analysis below is qualitative rather than numerical.

### Accuracy

- Structural accuracy is strong because invalid JSON tokens are masked out
  before selection.
- Schema accuracy is improved by restricting function names and parameter names
  to allowed values only.
- Semantic understanding still depends on the underlying LLM: if the model
  misunderstands the prompt, constrained decoding can keep the output valid,
  but it cannot magically make a weak model suddenly insightful.

### Speed

- Each generated token requires one model forward pass.
- Filtering adds extra Python-side checks, but it reduces wasted decoding on
  impossible outputs.
- Candidate pruning by first character helps avoid scanning the whole
  vocabulary as if we were checking every fish in the ocean just to find one
  sardine.

### Reliability

- Deterministic decoding improves reproducibility.
- The debug printer makes failure states inspectable.
- The layered validation approach reduces malformed outputs and schema drift.

### Current limitations

- The implementation is optimized for a constrained object format, not general
  free-form JSON generation.
- Some schema branches are intentionally narrow; for example, unconstrained
  arrays are not fully implemented in the current validator logic.
- Real-world performance depends on the chosen model and hardware.

## Challenges Faced

### Multi-character token handling

Tokenizer outputs are not single characters. A token can contain several
characters, spaces, or fragments of a literal. The solution is to simulate each
candidate token character by character before accepting it.

### Keeping syntax and schema in sync

A token can be syntactically valid but semantically wrong. For example, the
JSON can be well-formed while still naming a nonexistent parameter. The project
solves this by advancing both the state machine and schema guide in parallel.

### Literal edge cases

Numbers and booleans behave differently from quoted strings. The code handles
their completion carefully so that schema transitions occur only when the full
literal has been consumed.

## Testing Strategy

The implementation is validated through several layers:

### Functional test set

`data/input/function_calling_tests.json` provides prompts covering:

- numeric addition
- greeting generation
- string reversal
- square-root selection
- regex-based substitution

The expected behavior is that each prompt yields one valid JSON object with the
correct function name and argument extraction.

### Manual single-prompt checks

The `--prompt` flag makes it easy to reproduce individual cases and inspect the
exact output for one request.

### Debug tracing

The `--debug` flag prints token-by-token progress, state-machine states, schema
phases, and failure diagnostics. This is the main tool for understanding why a
token was rejected.

### Static analysis

`make lint` runs:

- `flake8`
- `mypy`

This catches style issues and type inconsistencies before runtime.

## Example Usage

### Full evaluation set

```bash
make run
```

Example output:

```text
Results written to data/output/function_calling_results.json
```

### Single prompt

```bash
python -m src --prompt "Reverse the string 'hello'"
```

Example output:

```json
{
  "prompt": "Reverse the string 'hello'",
  "name": "fn_reverse_string",
  "parameters": {
    "s": "hello"
  }
}
```

### Debug run

```bash
python -m src --debug --prompt "What is the square root of 16?"
```

This prints intermediate token decisions and validator states to help diagnose
decoding failures.

## Project Structure

- `src/__main__.py`: CLI entrypoint and constrained decoding loop
- `src/json_state.py`: JSON syntax state machine
- `src/schema_validator.py`: semantic schema tracker
- `src/token_filter.py`: token masking logic
- `src/debug.py`: debug output helpers
- `src/io_utils.py`: JSON and vocabulary loading helpers
- `llm_sdk/`: thin local wrapper over Hugging Face model loading
- `data/input/`: sample prompts and function definitions
- `data/output/`: generated results

## Resources

### Topic references

- Python documentation: https://docs.python.org/3/
- Pydantic documentation: https://docs.pydantic.dev/
- Hugging Face Transformers documentation:
  https://huggingface.co/docs/transformers/
- Hugging Face Hub documentation:
  https://huggingface.co/docs/huggingface_hub/
- OpenAI, "Introducing Structured Outputs in the API" for broader constrained
  generation context: https://openai.com/index/introducing-structured-outputs-in-the-api/

### AI usage

AI assistance was used for documentation and repository audit work reviewing explanations for clarity and completeness

The constrained decoding implementation itself remains defined by the source
code in this repository; all AI-generated documentation was reviewed and
adapted before being kept.
