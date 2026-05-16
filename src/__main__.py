import json

from llm_sdk.llm_sdk import Small_LLM_Model


def main() -> None:
    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()

    with open(vocab_path, "r", encoding="utf-8") as file:
        vocab = json.load(file)
    if isinstance(vocab, dict):
        for index, item in enumerate(list(vocab.items())[10000:10030]):
            print(index, item)
    elif isinstance(vocab, list):
        for index, item in enumerate(vocab[10000:10030]):
            print(index, item)
    else:
        print(type(vocab))


if __name__ == "__main__":
    main()
