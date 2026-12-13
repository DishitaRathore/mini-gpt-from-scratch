from dataclasses import asdict
from pathlib import Path
import tiktoken
import torch
from transformers import GPT2LMHeadModel

from gpt2.model import GPT, GPTConfig


@torch.no_grad()
def copy_gpt2_weights(model, reference):
    source = reference.transformer

    model.tokens.weight.copy_(source.wte.weight)
    model.positions.weight.copy_(source.wpe.weight)
    model.norm.load_state_dict(source.ln_f.state_dict())

    for block, source_block in zip(model.blocks, source.h):
        block.attention_norm.load_state_dict(source_block.ln_1.state_dict())
        block.mlp_norm.load_state_dict(source_block.ln_2.state_dict())

        projections = (
            (block.attention.qkv, source_block.attn.c_attn),
            (block.attention.output, source_block.attn.c_proj),
            (block.mlp[0], source_block.mlp.c_fc),
            (block.mlp[2], source_block.mlp.c_proj),
        )
        for target, original in projections:
            target.weight.copy_(original.weight.T)
            target.bias.copy_(original.bias)


def main():
    print("Loading the public GPT-2 checkpoint...")
    reference = GPT2LMHeadModel.from_pretrained(
        "openai-community/gpt2",
        use_safetensors=True,
        attn_implementation="eager",
    ).eval()

    config = GPTConfig(
        vocab_size=50_257,
        context=1_024,
        layers=12,
        heads=12,
        width=768,
    )
    model = GPT(config).eval()
    copy_gpt2_weights(model, reference)

    tokenizer = tiktoken.get_encoding("gpt2")
    prompt = "The history of London"
    token_ids = torch.tensor(
        [tokenizer.encode_ordinary(prompt)],
        dtype=torch.long,
    )

    with torch.inference_mode():
        expected = reference(token_ids).logits[:, -1, :]
        actual, _ = model(token_ids)
        actual = actual[:, -1, :]

    max_difference = (actual - expected).abs().max().item()
    print(f"Largest logit difference: {max_difference:.6f}")

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-3)

    next_id = actual[0].argmax().item()
    print(f"Highest-scoring next token: {tokenizer.decode([next_id])!r}")
    print("Passed: your GPT-2 matches the reference on this prompt.")
    output = Path(__file__).resolve().parent / "runs" / "gpt2-124m-pretrained.pt"
    output.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(config),
            "tokenizer": {"name": "gpt2"},
        },
        output,
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()