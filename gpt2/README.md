# GPT-2 from Scratch in PyTorch

I extended my Tiny Shakespeare project with a GPT-2-style transformer in
PyTorch. I trained a small model from random weights on WikiText-2, then
checked my implementation against OpenAI's public GPT-2 124M weights.
Both models run through the same `GPT` class.

The implementation includes causal multi-head attention with a fused QKV
projection, learned token and position embeddings, GELU feed-forward
layers, residual connections, and tied input and output weights.

## Results

My WikiText-2 model uses 4 layers, 4 attention heads, a width of 128,
and a context window of 128 tokens. I trained it on my Mac using CPU.
Training can resume from a saved checkpoint.

| WikiText-2 checkpoint | Held-out batch loss |
| --- | ---: |
| Step 20 | 10.1078 |
| Step 120 | 7.6573 |
| Step 620 | 6.7150 |

For the GPT-2 124M check, I copied the public pretrained weights into
my implementation and compared all 50,257 next-token scores with
Hugging Face's reference implementation. The largest absolute difference
was **0.000183** for the prompt `The history of London`.

With the public weights loaded, my model generated this continuation:

> The history of London as a vibrant, attractive, diverse city that
> attracts a large number of new investment and investment opportunities
> has taken a back seat to the changing needs of its people and its
> financial sector.

## Setup

Run these commands from the repository root. If you already have a
working `.venv`, activate it and install the dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r gpt2/requirements.txt
```

## Train the small model

Prepare GPT-2 token IDs from WikiText-2, train for 20 steps, then resume
for 100 more steps.

```bash
python -m gpt2.prepare --dataset wikitext2
python -u -m gpt2.train --dataset wikitext2
python -u -m gpt2.train --dataset wikitext2 --resume gpt2/runs/wikitext2-smoke.pt --steps 100
```

Generate a continuation from the step-120 checkpoint.

```bash
python -m gpt2.generate --checkpoint gpt2/runs/wikitext2-120.pt --prompt "The history of London" --tokens 40 --temperature 0.8 --top-k 40
```

## Verify GPT-2 124M and run the interactive demo

The first command downloads the public GPT-2 weights, compares the
predictions, and saves a local checkpoint. The second loads the
checkpoint once and accepts multiple prompts. Type `/quit` to exit.
Each prompt starts its own text continuation.

```bash
python -u -m gpt2.check_pretrained
python -m gpt2.generate --checkpoint gpt2/runs/gpt2-124m-pretrained.pt --interactive --tokens 60 --temperature 0.8 --top-k 40
```

Prepared data and checkpoints are stored locally in `gpt2/data/` and
`gpt2/runs/`.

## References

- [Andrej Karpathy's GPT-2 reproduction tutorial](https://youtu.be/l8pRSuU81PU)
- [Karpathy's build-nanogpt repository](https://github.com/karpathy/build-nanogpt)
- [WikiText-2 dataset](https://huggingface.co/datasets/Salesforce/wikitext)
- [OpenAI's pretrained GPT-2 weights](https://huggingface.co/openai-community/gpt2)