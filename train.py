import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from model import Decoder


PAD, BOS, EOS, EN, VI, JA, UNK = range(7)
LANGUAGE = {"vi": VI, "ja": JA}


def demo_examples():
    phrases = [
        ("mot", "ichi", "one"),
        ("hai", "ni", "two"),
        ("ba", "san", "three"),
        ("bon", "yon", "four"),
        ("nam", "go", "five"),
    ]
    return [
        {"lang": lang, "source": f"{first[i]} {second[i]}", "target": f"{first[2]} {second[2]}"}
        for first in phrases
        for second in phrases
        for i, lang in enumerate(LANGUAGE)
    ]


def examples(path):
    if path is None:
        return demo_examples()
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_data(rows, field, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row[field]].append(row)
    keys = list(groups)
    if len(keys) < 3:
        raise ValueError("At least three independent groups are required")
    order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed)).tolist()
    holdout = max(1, len(keys) // 10)
    boundaries = (order[2 * holdout:], order[:holdout], order[holdout:2 * holdout])
    return [[row for index in split for row in groups[keys[index]]] for split in boundaries]


def vocabulary(texts):
    return {char: index for index, char in enumerate(sorted(set("".join(texts))), start=7)}


def encode(text, vocab):
    return [vocab.get(char, UNK) for char in text]


def translation_batch(rows):
    tokens, targets, sources = zip(*rows)
    return (
        pad_sequence(tokens, batch_first=True, padding_value=PAD),
        pad_sequence(targets, batch_first=True, padding_value=-100),
        pad_sequence(sources, batch_first=True, padding_value=PAD),
    )


def translation_row(row, vocab, context):
    source = encode(row["source"], vocab)[:(context - 2) // 2]
    target = encode(row["target"], vocab)[:context - len(source) - 2]
    language = LANGUAGE[row["lang"]]
    prefix = [language] + source
    tokens = prefix + [EN] + target
    targets = [-100] * len(prefix) + target + [EOS]
    source_mask = [PAD] + [language] * len(source) + [PAD] * (len(target) + 1)
    return tuple(torch.tensor(values) for values in (tokens, targets, source_mask))


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    loss, count, correct = 0.0, 0, 0
    usage = defaultdict(lambda: 0)
    for tokens, targets, sources in batches:
        logits, _, routing = model(tokens.to(device))
        targets = targets.to(device)
        mask = targets != -100
        loss += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()
        correct += ((logits.argmax(-1) == targets) & mask).sum().item()
        count += mask.sum().item()
        for lang, code in LANGUAGE.items():
            if routing:
                usage[lang] += torch.stack(routing)[:, sources.to(device) == code].sum((0, 1)).cpu()
    return {
        "perplexity": math.exp(min(loss / count, 80)),
        "token_accuracy": correct / count,
        "expert_fractions": {
            lang: (load / load.sum().clamp_min(1)).tolist() for lang, load in usage.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Compare dense and routed translation decoders.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--variant", choices=("dense", "top1", "top2", "shared", "active-match"), default="top2")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.context < 4 or args.epochs < 1:
        parser.error("context must be at least 4 and epochs must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train, validation, test = split_data(examples(args.data), "target", args.seed)
    vocab = vocabulary(row[key] for row in train for key in ("source", "target"))
    batches = [
        DataLoader([translation_row(row, vocab, args.context) for row in split],
                   batch_size=16, shuffle=index == 0, collate_fn=translation_batch)
        for index, split in enumerate((train, validation, test))
    ]
    model = Decoder(len(vocab) + 7, args.variant, context=args.context).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best_loss, best_state = math.inf, None
    for epoch in range(args.epochs):
        model.train()
        for tokens, targets, _ in batches[0]:
            optimizer.zero_grad()
            logits, balance, _ = model(tokens.to(args.device))
            loss = F.cross_entropy(logits.flatten(0, 1), targets.to(args.device).flatten())
            (loss + 0.01 * balance).backward()
            optimizer.step()
        metrics = evaluate(model, batches[1], args.device)
        if metrics["perplexity"] < best_loss:
            best_loss = metrics["perplexity"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(json.dumps({"epoch": epoch + 1, "validation": metrics}))
    model.load_state_dict(best_state)
    print(json.dumps({"variant": args.variant, "parameters": model.parameter_counts(),
                      "test": evaluate(model, batches[2], args.device)}))
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"weights": best_state, "vocab": vocab, "variant": args.variant,
                    "context": args.context}, args.checkpoint)


if __name__ == "__main__":
    main()
