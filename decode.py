import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from model import Decoder
from train import EN, EOS, LANGUAGE, encode


def sample(logits, strategy, k, p, generator):
    if strategy == "greedy":
        return logits.argmax().item()
    if strategy == "top-k":
        values, indices = logits.topk(min(k, logits.numel()))
        draw = torch.multinomial(values.softmax(0), 1, generator=generator)
        return indices[draw].item()
    values, indices = logits.sort(descending=True)
    probabilities = values.softmax(0)
    excluded = probabilities.cumsum(0) - probabilities >= p
    probabilities = probabilities.masked_fill(excluded, 0)
    draw = torch.multinomial(probabilities, 1, generator=generator)
    return indices[draw].item()


@torch.inference_mode()
def decode(predict, prompt, eos, args):
    generator = torch.Generator(device=prompt.device).manual_seed(args.seed)
    if args.strategy != "beam" or args.beams == 1:
        strategy = "greedy" if args.strategy == "beam" else args.strategy
        sequence, score = prompt, 0.0
        for _ in range(args.max_new_tokens):
            logits = predict(sequence.unsqueeze(0))[0]
            token = sample(logits, strategy, args.top_k, args.top_p, generator)
            score += logits.log_softmax(0)[token].item()
            sequence = torch.cat((sequence, sequence.new_tensor([token])))
            if token == eos:
                break
        return sequence[len(prompt):], score

    beams = [(0.0, prompt)]
    for _ in range(args.max_new_tokens):
        active = [(score, seq) for score, seq in beams if seq[-1].item() != eos or len(seq) == len(prompt)]
        if not active:
            break
        candidates = [(score, seq) for score, seq in beams if len(seq) > len(prompt) and seq[-1].item() == eos]
        scores = predict(torch.stack([seq for _, seq in active])).log_softmax(-1)
        values, indices = scores.topk(min(args.beams, scores.size(-1)), dim=-1)
        for (score, seq), row_values, row_indices in zip(active, values.tolist(), indices.tolist()):
            for value, token in zip(row_values, row_indices):
                candidates.append((score + value, torch.cat((seq, seq.new_tensor([token])))))
        beams = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)[:args.beams]
    score, best = beams[0]
    return best[len(prompt):], score


def main():
    parser = argparse.ArgumentParser(description="Decode with greedy, top-k, top-p or beam search.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--hf-model")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--stories", type=Path)
    parser.add_argument("--lang", choices=LANGUAGE, default="vi")
    parser.add_argument("--strategy", choices=("greedy", "top-k", "top-p", "beam"), default="greedy")
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if min(args.max_new_tokens, args.top_k, args.beams) < 1 or not 0 < args.top_p <= 1:
        parser.error("token count, k and beam width must be positive, and p must be in (0, 1]")
    torch.set_num_threads(1)

    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        vocab = saved["vocab"]
        model = Decoder(len(vocab) + 7, saved["variant"], context=saved["context"])
        model.load_state_dict(saved["weights"])
        eos = EOS
        inverse = {value: key for key, value in vocab.items()}

        def prepare(text):
            prompt = [LANGUAGE[args.lang], *encode(text, vocab), EN]
            if len(prompt) + args.max_new_tokens - 1 > saved["context"]:
                parser.error("prompt and generation exceed checkpoint context")
            return torch.tensor(prompt, device=args.device)

        def reference_tokens(text):
            return encode(text, vocab)

        def predict(tokens):
            logits = model(tokens)[0][:, -1].clone()
            logits[:, :eos] = -torch.inf
            logits[:, eos + 1:7] = -torch.inf
            return logits

        def render(tokens):
            return "".join(inverse.get(token, "") for token in tokens)
    else:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            parser.error("install transformers to use --hf-model")
        tokenizer = AutoTokenizer.from_pretrained(args.hf_model)
        model = AutoModelForCausalLM.from_pretrained(args.hf_model)
        eos = tokenizer.eos_token_id

        def prepare(text):
            tokens = tokenizer(text, return_tensors="pt").input_ids[0]
            if not len(tokens):
                parser.error("prompt must contain at least one token")
            return tokens.to(args.device)

        def reference_tokens(text):
            return tokenizer.encode(text, add_special_tokens=False)

        def predict(tokens):
            return model(input_ids=tokens, use_cache=False).logits[:, -1]

        def render(tokens):
            return tokenizer.decode(tokens, skip_special_tokens=True)

    model.to(args.device).eval()

    def generate(text):
        prompt = prepare(text)
        start = perf_counter()
        output, score = decode(predict, prompt, eos, args)
        generated = output.tolist()
        result = {"text": render(generated), "tokens": len(generated),
                  "log_probability": score, "seconds": perf_counter() - start}
        return result, [token for token in generated if token != eos]

    if args.prompt is not None:
        print(json.dumps(generate(args.prompt)[0], ensure_ascii=False))
        return

    runs, token_f1 = [], []
    with args.stories.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, 1):
            if not line.strip():
                continue
            story = json.loads(line)
            result, generated = generate(story["prompt"])
            expected = reference_tokens(story["completion"])
            overlap = sum((Counter(generated) & Counter(expected)).values())
            f1 = 2 * overlap / max(1, len(generated) + len(expected))
            token_f1.append(f1)
            runs.append(result)
            print(json.dumps(dict(row=index, token_f1=f1, **result), ensure_ascii=False))
    if not runs:
        parser.error("stories file contains no examples")
    total_tokens = sum(result["tokens"] for result in runs)
    total_score = sum(result["log_probability"] for result in runs)
    print(json.dumps({"strategy": args.strategy, "examples": len(runs),
                      "generation_perplexity": math.exp(min(-total_score / total_tokens, 80)),
                      "mean_token_f1": mean(token_f1),
                      "mean_seconds": mean(result["seconds"] for result in runs)}))


if __name__ == "__main__":
    main()
