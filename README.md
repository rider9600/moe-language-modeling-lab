# MoE Language Modeling Lab

A PyTorch lab for comparing sparse expert routing, pretraining optimizers, and
autoregressive decoding. The built-in datasets let you run all three experiments
on CPU. The training and evaluation scripts also accept JSONL datasets.

Install dependencies with `python -m pip install -r requirements.txt` in a virtual environment.

## Mixture of experts

`python train.py --variant top2 --checkpoint results/translation.pt` trains a
causal character decoder with target-only loss, then reports test perplexity,
token accuracy and expert routing fractions by source language. The final JSON
also reports total and active parameters. The active count includes all shared
model parameters and only the selected experts in each layer. Compare
`dense`, `top1`, `top2`, `shared` and `active-match`. The active-matched
variant uses two experts with half the hidden width of the dense feed-forward
layer. Router parameters and the second expert's output bias add a small overhead.

Pass `--data parallel.jsonl` to train on your own parallel data. Each line
needs `lang` (`vi` or `ja`), `source` and `target` fields. Splits group
parallel translations by target text.

## Optimizers

`python compare.py --optimizer all` compares AdamW, NAdamW, Lion, Muon and
Sophia-G with the same model initialization and grouped data splits. Pass
`--data corpus.jsonl` with `document` and `text` fields to use your own corpus.
Rows with the same document ID stay in the same split.

## Decoding

`python decode.py --checkpoint results/translation.pt --prompt "mot hai" --strategy beam`
uses a checkpoint from the translation experiment. Change `--strategy` to
`greedy`, `top-k` or `top-p` to compare methods. For Pythia, install
`transformers` and pass `--hf-model EleutherAI/pythia-160m` in place of
`--checkpoint`. Search scores the current prefixes with forward passes and
recomputes their attention state at each step.

Use `--stories stories.jsonl` instead of `--prompt` to score a batch of story
continuations. Each line takes `prompt` and `completion` fields. The final JSON
record reports generated-token perplexity, mean token F1, and mean decoding time.

## Project layout

| File | Purpose |
| --- | --- |
| `model.py` | Causal decoder, feed-forward baselines, and expert routing |
| `train.py` | Translation training, checkpoint selection, and routing metrics |
| `optimizers.py` | Five optimizer implementations |
| `compare.py` | Next-token pretraining benchmark |
| `decode.py` | Token selection, beam search, and continuation evaluation |

## Reference

Experiment design adapted from [Krithik Kambhampati's MoE, optimizers, and decoding project](https://github.com/krithikkambhampati/moe-optimizers-decoding).
