.PHONY: install run run-debug debug clean lint lint-strict

PC = python3

SET_UVCACHE =   UV_CACHE_DIR=/tmp/$(USER)/.cache/uv \
                UV_PROJECT_ENVIRONMENT=/tmp/$(USER)/.venv \
                UV_PYTHON_INSTALL_DIR=/tmp/$(USER)/.uv/python \
                HF_HOME=/tmp/$(USER)/.cache/huggingface \

install:
	$(SET_UVCACHE) uv venv
	ln -sfn /tmp/$(USER)/.venv .venv

sync:
	$(SET_UVCACHE) uv sync

run:
	$(SET_UVCACHE) uv run python -m src $(ARGS)

run-debug:
	$(SET_UVCACHE) uv run python -m src --debug $(ARGS)

debug:
	uv run python -m pdb -m src

clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d -name ".mypy_cache" -exec rm -rf {} +

fclean: clean
	UV_CACHE_DIR=/tmp/$(USER)/.cache/uv uv cache clean
	rm -rf /tmp/$(USER)/.cache/huggingface
	rm -rf /tmp/$(USER)/.venv
	rm -rf .venv

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
