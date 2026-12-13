import argparse
from pathlib import Path

import torch


def prepare_shakespeare(folder):
    text = (folder.parent / "input.txt").read_text(encoding="utf-8")
    characters = sorted(set(text))
    character_ids = {char: index for index, char in enumerate(characters)}
    split = int(len(text) * 0.9)

    train_ids = [character_ids[char] for char in text[:split]]
    val_ids = [character_ids[char] for char in text[split:]]
    tokenizer_info = {"name": "character", "characters": characters}
    return train_ids, val_ids, tokenizer_info, len(characters)


def prepare_wikitext():
    import tiktoken
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    tokenizer = tiktoken.get_encoding("gpt2")

    train_text = "\n".join(dataset["train"]["text"])
    val_text = "\n".join(dataset["validation"]["text"])
    train_ids = tokenizer.encode_ordinary(train_text)
    val_ids = tokenizer.encode_ordinary(val_text)

    return train_ids, val_ids, {"name": "gpt2"}, tokenizer.n_vocab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["shakespeare", "wikitext2"],
        default="shakespeare",
    )
    args = parser.parse_args()

    folder = Path(__file__).resolve().parent
    if args.dataset == "shakespeare":
        train_ids, val_ids, tokenizer_info, vocab_size = prepare_shakespeare(folder)
    else:
        train_ids, val_ids, tokenizer_info, vocab_size = prepare_wikitext()

    output = folder / "data" / f"{args.dataset}.pt"
    output.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "train": torch.tensor(train_ids, dtype=torch.long),
            "val": torch.tensor(val_ids, dtype=torch.long),
            "dataset": args.dataset,
            "tokenizer": tokenizer_info,
            "vocab_size": vocab_size,
        },
        output,
    )

    print(f"Vocabulary: {vocab_size:,} tokens")
    print(f"Training tokens: {len(train_ids):,}")
    print(f"Validation tokens: {len(val_ids):,}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()