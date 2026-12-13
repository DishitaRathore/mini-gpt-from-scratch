import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from gpt2.model import GPT, GPTConfig


def get_batch(tokens, batch_size, context):
    starts = torch.randint(len(tokens) - context, (batch_size,))
    positions = starts[:, None] + torch.arange(context + 1)
    windows = tokens[positions]

    inputs = windows[:, :-1]
    targets = windows[:, 1:]
    return inputs, targets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["shakespeare", "wikitext2"],
        default="shakespeare",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    if args.steps < 1:
        parser.error("--steps must be at least 1.")

    torch.manual_seed(1337)
    folder = Path(__file__).resolve().parent
    data = torch.load(
        folder / "data" / f"{args.dataset}.pt",
        map_location="cpu",
        weights_only=True,
    )

    batch_size = 2 if args.dataset == "wikitext2" else 4
    config = GPTConfig(
        vocab_size=data["vocab_size"],
        context=128,
        layers=4,
        heads=4,
        width=128,
    )
    start_step = 0

    if args.resume is not None:
        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint["tokenizer"] != data["tokenizer"]:
            parser.error("The checkpoint and dataset must use the same tokenizer.")

        config = GPTConfig(**checkpoint["config"])
        start_step = checkpoint["step"]

    model = GPT(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    if args.resume is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        print(f"Resuming from step {start_step}")

    # Use the same held-out batch at the start and end of this run.
    val_inputs, val_targets = get_batch(data["val"], batch_size, config.context)
    model.eval()
    with torch.no_grad():
        _, initial_loss = model(val_inputs, val_targets)
    print(f"Step {start_step} | validation loss: {initial_loss.item():.4f}")

    # Start this training chunk with a new sequence of random batches.
    torch.manual_seed(1337 + start_step)

    last_step = start_step + args.steps
    model.train()
    for step in range(start_step + 1, last_step + 1):
        inputs, targets = get_batch(data["train"], batch_size, config.context)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()

        if step % 10 == 0 or step == last_step:
            print(f"Step {step} | training loss: {loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        _, final_loss = model(val_inputs, val_targets)
    print(f"Step {last_step} | validation loss: {final_loss.item():.4f}")

    suffix = "smoke" if start_step == 0 and last_step == 20 else str(last_step)
    output = folder / "runs" / f"{args.dataset}-{suffix}.pt"
    output.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "tokenizer": data["tokenizer"],
            "step": last_step,
        },
        output,
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()