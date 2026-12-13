import argparse
from pathlib import Path

import torch

from gpt2.model import GPT, GPTConfig


def main():
    folder = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=folder / "runs" / "shakespeare-smoke.pt",
    )
    parser.add_argument("--prompt", default="ROMEO:")
    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if not args.prompt or args.tokens < 0:
        parser.error("Use a nonempty prompt and a nonnegative token count.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than zero.")
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    config = GPTConfig(**checkpoint["config"])
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer_info = checkpoint["tokenizer"]
    characters = tokenizer_info.get("characters")

    if characters is not None:
        character_ids = {
            char: index for index, char in enumerate(characters)
        }
    else:
        import tiktoken

        tokenizer = tiktoken.get_encoding(tokenizer_info["name"])

    torch.manual_seed(args.seed)

    def continue_text(prompt):
        if characters is not None:
            prompt_ids = [character_ids[char] for char in prompt]
        else:
            prompt_ids = tokenizer.encode_ordinary(prompt)

        token_ids = torch.tensor([prompt_ids], dtype=torch.long)

        with torch.inference_mode():
            for _ in range(args.tokens):
                context = token_ids[:, -config.context:]
                logits, _ = model(context)
                scores = logits[:, -1, :] / args.temperature

                if args.top_k is None:
                    probabilities = scores.softmax(dim=-1)
                    next_id = torch.multinomial(probabilities, num_samples=1)
                else:
                    k = min(args.top_k, scores.size(-1))
                    values, indices = scores.topk(k, dim=-1)
                    probabilities = values.softmax(dim=-1)
                    choice = torch.multinomial(probabilities, num_samples=1)
                    next_id = indices.gather(1, choice)

                token_ids = torch.cat((token_ids, next_id), dim=1)

        result = token_ids[0].tolist()
        if characters is not None:
            return "".join(characters[index] for index in result)
        return tokenizer.decode(result)

    if not args.interactive:
        try:
            print(continue_text(args.prompt))
        except KeyError as error:
            parser.error(f"The vocabulary does not contain {error.args[0]!r}.")
        return

    print("Model ready. Enter a prompt or type /quit to exit.")
    while True:
        try:
            prompt = input("\nPrompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if prompt.strip() == "/quit":
            break
        if not prompt.strip():
            continue

        try:
            print(continue_text(prompt))
        except KeyError as error:
            print(f"The vocabulary does not contain {error.args[0]!r}.")

if __name__ == "__main__":
    main()