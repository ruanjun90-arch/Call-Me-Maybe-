*This project has been created as part of the 42 curriculum by juruan.*

# Call Me Maybe — Introduction to Function Calling in LLMs

## Description

**Call Me Maybe** is a constrained-decoding function-calling engine built on
top of the Qwen3-0.6B language model.  Given a natural-language request and a
catalogue of callable functions, the program generates exactly one valid JSON
object that names the selected function and supplies its typed arguments.

The core insight is that raw LLM generation is unreliable for structured
output — a 0.6B-parameter model succeeds roughly 30 % of the time when asked
to produce JSON through prompting alone.  Constrained decoding closes the gap
by filtering every candidate token against a JSON syntax checker **and** a
schema-aware validator before the token is accepted, achieving 100 % parseable
output with over 90 % semantic accuracy.

At runtime, each prompt goes through six stages:

1. A structured instruction prompt is assembled from the function catalogue and
   the user request.
2. The prompt is tokenized and fed to the causal LLM, which returns next-token
   logits.
3. A **JSON state machine** prunes tokens that would break JSON syntax.
4. A **schema guide** prunes tokens that would violate the function schema
   (wrong key, wrong type, invalid enum value, …).
5. The highest-logit surviving token is selected (greedy decoding).
6. Steps 2–5 repeat until a complete JSON object is produced.

## Instructions

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.11 |
| uv | latest |
| Disk / network | first run downloads the Qwen3-0.6B weights from Hugging Face |

### Installation

```bash
uv sync            # install project dependencies
```

### Running

```bash
# full evaluation set (default input/output paths)
uv run python -m src

# single prompt
uv run python -m src --prompt "What is the sum of 2 and 3?"

# custom paths
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input  data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json

# debug mode — prints token-by-token state transitions
uv run python -m src --debug --prompt "Greet shrek"
```

### Makefile targets

| Target | Purpose |
|---|---|
| `make install` | Create the virtual environment |
| `make run` | Execute the main script |
| `make debug` | Run with Python's built-in debugger |
| `make clean` | Remove `__pycache__`, `.mypy_cache`, etc. |
| `make lint` | Run `flake8` and `mypy` with required flags |

### CLI options

| Flag | Description | Default |
|---|---|---|
| `--prompt` | Run a single prompt instead of the full test set | — |
| `--input` | Path to the prompts JSON file | `data/input/function_calling_tests.json` |
| `--functions_definition` | Path to the function definitions JSON file | `data/input/functions_definition.json` |
| `--output` | Path to the output JSON file | `data/output/function_calling_results.json` |
| `--max-tokens` | Maximum tokens generated per sample | 200 |
| `--debug` | Enable coloured token-by-token logs | off |

## Algorithm Explanation

### 1 — Prompt construction

`build_prompt()` serializes the function catalogue into a compact JSON block
and wraps it in a strict instruction template that specifies the expected
output format, includes a one-shot example, and asks the model to extract
argument values exactly as they appear in the user request.

### 2 — Constrained-decoding loop (`generate_json`)

```
prompt  →  tokenize  →  logits  →  mask invalid  →  pick best  →  advance state
                          ↑                                           |
                          └───────────── append token ←───────────────┘
```

Each iteration:

1. The model produces logits over the full vocabulary.
2. `TokenFilter.mask_invalid_tokens()` sets every illegal token's logit to
   −∞.
3. The token with the highest remaining logit is selected.
4. Every character in the token is fed to the JSON state machine and, when a
   complete key or value is emitted, to the schema guide.
5. The loop terminates when the state machine reaches `END`.

### 3 — JSON state machine (`JSONStateMachine`)

A finite-state automaton that tracks the syntactic position inside a JSON
object.  States include object boundaries, key parsing, colon and comma
separators, string values, numeric literals, and boolean literals.  At every
character the automaton returns the set of characters that may legally follow,
and any character outside that set is rejected.

The automaton also tracks `stack_depth` to support nested objects (e.g. the
`parameters` sub-object inside the top-level object).

### 4 — Schema guide (`SchemaGuide`)

A semantic layer on top of the syntax checker.  It enforces:

- the required key order: `"name"` → `"parameters"`;
- the set of valid function names;
- the set of valid parameter keys for the chosen function;
- type-level and enum-level constraints on parameter values.

Its `allowed_string()` method returns the list of strings that may legally
appear at the current position, enabling the token filter to reject prefixes
that cannot lead to any valid completion.

### 5 — Token-level filtering (`TokenFilter`)

The workhorse of constrained decoding.  For each candidate token it:

1. **First-character pruning** — only tokens whose first character is in the
   state machine's allowed set are considered.
2. **Syntax simulation** — a cloned state machine is advanced through every
   character in the token; any illegal transition eliminates the candidate.
3. **Schema simulation** — a cloned schema guide is advanced in parallel;
   prefix mismatches against allowed strings or literals eliminate the
   candidate.

Because filtering happens *before* selection, structurally or semantically
invalid continuations are never emitted.

## Design Decisions

### Greedy deterministic decoding

The implementation always picks the single highest-logit valid token.  This
makes output reproducible and debugging straightforward: there is exactly one
token path to inspect when something goes wrong, rather than a forest of
sampled alternatives.

### Separation of syntax and semantics

Three distinct components handle three concerns:

| Component | Responsibility |
|---|---|
| `JSONStateMachine` | JSON grammar correctness |
| `SchemaGuide` | Function-schema conformance |
| `TokenFilter` | Combining both into a logit mask |

Keeping them separate makes each one easier to test, easier to reason about,
and easier to extend without touching the others.

### Prefix-aware multi-character validation

BPE tokens often contain several characters.  The filter therefore simulates
each token character-by-character against cloned state copies, checking
validity at every step.  A token that starts legally but ends illegally is
still rejected.

### Shallow-copy-with-targeted-isolation strategy

Deep-copying full model objects for every candidate token was prohibitively
expensive.  The solution uses Pydantic's `model_copy()` (shallow) and manually
copies only the `remaining_params` list — the sole mutable field that is
modified during simulation.  This reduced wall-clock time from over 6 minutes
to under 5 minutes for the default test set.

## Performance Analysis

### Accuracy

- **Structural accuracy**: 100 % — every output is parseable JSON that
  conforms to the declared schema.
- **Semantic accuracy**: > 90 % on the bundled test set — the model correctly
  selects the function and extracts arguments for a wide range of prompt
  styles.
- **Remaining weakness**: semantic understanding is bounded by the underlying
  0.6B-parameter model.  Constrained decoding guarantees valid structure but
  cannot compensate when the model fundamentally misunderstands the prompt.

### Speed

- The full 11-prompt default test set completes in approximately 4–5 minutes
  on standard hardware.
- Candidate pruning by first character avoids scanning the entire vocabulary at
  every step.
- Shallow copies with targeted list isolation keep per-token overhead low.

### Reliability

- Deterministic greedy decoding produces identical results across runs given
  the same model weights and input.
- The `--debug` flag enables full token-by-token tracing for post-mortem
  analysis.

## Challenges Faced

### Multi-character token simulation

BPE tokens are not single characters.  A token such as `Ġcat` encodes a
leading space followed by three letters.  The decoder must simulate every
character against the state machine before deciding whether the token is
acceptable, which required cloning both the syntax and semantic state for each
candidate.

### Byte-level vocabulary encoding

The Qwen tokenizer maps raw bytes to non-ASCII Unicode code points.  Spaces,
for instance, appear as `Ġ` (U+0120) in the vocabulary rather than as the
literal space character.  Without normalization the token filter could never
select space-containing tokens, resulting in outputs with missing or corrupted
whitespace.  Building a reverse byte-to-Unicode table and normalizing at
vocabulary-load time resolved the issue.

### Keeping syntax and schema in lockstep

A token can be syntactically valid JSON yet semantically wrong — for example,
a well-formed string that names a nonexistent parameter.  Advancing the state
machine and the schema guide in parallel for every character, and rejecting
tokens at the first divergence, was essential to prevent schema drift.

### Copy-cost trade-off

Naïvely deep-copying full Pydantic models for every candidate token caused a
6-minute runtime that exceeded the 5-minute budget.  Profiling revealed that
the `functions` list (large, read-only) was being deep-copied millions of
times.  Switching to shallow copy with manual isolation of the single mutable
field (`remaining_params`) brought the runtime within budget.

## Testing Strategy

### Functional test set

`data/input/function_calling_tests.json` covers numeric operations, greeting
generation, string reversal, square-root selection, and regex-based
substitution — exercising single-parameter, multi-parameter, and
free-text-value scenarios.

### Single-prompt smoke tests

The `--prompt` flag allows rapid iteration on individual cases:

```bash
uv run python -m src --prompt "Reverse the string 'hello'"
```

### Debug tracing

`--debug` prints coloured, token-by-token diagnostics including the current
state-machine state, schema phase, accumulated buffer, and the set of allowed
characters / strings.  This is the primary tool for diagnosing why a token was
accepted or rejected.

### Static analysis

`make lint` runs `flake8` for style and `mypy` for type correctness with the
flags required by the project specification.

### Edge-case validation

Manual tests include empty strings, large numbers, special characters,
malformed input JSON, and missing input files to verify graceful error
handling.

## Example Usage

### Full evaluation

```bash
uv run python -m src
```

```text
Results written to data/output/function_calling_results.json
```

### Single prompt

```bash
uv run python -m src --prompt "Reverse the string 'hello'"
```

```json
{
  "prompt": "Reverse the string 'hello'",
  "name": "fn_reverse_string",
  "parameters": {
    "s": "hello"
  }
}
```

### Debug trace

```bash
uv run python -m src --debug --prompt "What is the square root of 16?"
```

Produces coloured step-by-step output showing each token decision, the
state-machine state, the schema phase, and the accumulated buffer.

## Project Structure

```
.
├── src/
│   ├── __init__.py
│   ├── __main__.py          # CLI entrypoint and constrained-decoding loop
│   ├── json_state.py        # JSON syntax state machine
│   ├── schema_validator.py  # Semantic schema tracker
│   ├── token_filter.py      # Token masking logic
│   ├── debug.py             # Coloured debug output helpers
│   └── io_utils.py          # JSON and vocabulary loading
├── llm_sdk/                 # Thin wrapper over the Hugging Face model
├── data/
│   ├── input/               # Sample prompts and function definitions
│   └── output/              # Generated results (not committed)
├── Makefile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Resources

### References

- [Python documentation](https://docs.python.org/3/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [OpenAI — Introducing Structured Outputs in the API](https://openai.com/index/introducing-structured-outputs-in-the-api/)
  (background on constrained generation in production systems)

### AI usage

AI assistance was used for:

- **Documentation**: reviewing and refining explanations in this README for
  clarity and completeness.
- **Debugging guidance**: discussing design trade-offs and diagnosing issues
  such as the byte-level vocabulary encoding mismatch.

The constrained-decoding implementation, state machine, schema validator, and
token filter were written and debugged by the author.  All AI-generated text
was reviewed, adapted, and validated before inclusion.
