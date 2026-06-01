import json

from llm_sdk import Small_LLM_Model


def main() -> None:
    model = Small_LLM_Model()

    # 第一步：测试最简单的生成
    test_prompt = "What is the sum of 2 and 3?"

    # 把文字变成 token IDs
    input_ids = model.encode(test_prompt)
    if hasattr(input_ids, 'tolist'):
        input_ids = input_ids.tolist()[0]
    print("Input IDs:", input_ids)

    # 跑一次 get_logits，看看输出长什么样
    logits = model.get_logits_from_input_ids(input_ids)
    print("Logits length:", len(logits))


if __name__ == "__main__":
    main()
