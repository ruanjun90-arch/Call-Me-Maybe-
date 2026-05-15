
from src.json_state import JSONStateMachine


def main() -> None:
    sm = JSONStateMachine()
    for char in '{"a": 1, "b": 2}':
        print(f"hello {char!r}", end=" ")
        sm.feed(char)
        print(f"-> state={sm.state.value}, depth={sm.stack_depth}")


if __name__ == "__main__":
    main()
