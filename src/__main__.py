
from src.json_state import JSONStateMachine


def main() -> None:
    machine = JSONStateMachine()
    output = ""

    while not machine.is_done():
        allowed = machine.allowed_fragments()
        fragment = allowed[0]
        output += fragment
        machine.advance(fragment)

    print(output)


if __name__ == "__main__":
    main()
