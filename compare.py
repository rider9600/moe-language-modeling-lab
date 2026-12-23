import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import Decoder
from optimizers import OPTIMIZERS, PretrainingOptimizer
from train import BOS, EOS, encode, examples, split_data, vocabulary


def language_batch(batch):
    return tuple(torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=pad)
                 for values, pad in zip(zip(*batch), (0, -100)))


def build_chunks(rows, vocab, context):
    chunks = []
    for row in rows:
        tokens = [BOS] + encode(row["text"], vocab) + [EOS]
        for start in range(0, len(tokens) - 1, context):
            window = torch.tensor(tokens[start:start + context + 1])
            chunks.append((window[:-1], window[1:]))
    return chunks


def cross_entropy(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    total, count = 0.0, 0
    for tokens, targets in batches:
        logits = model(tokens.to(device))[0]
        total += cross_entropy(logits, targets.to(device)).item()
        count += (targets != -100).sum().item()
    return total / count


def run(name, chunks, vocab_size, args):
    torch.manual_seed(args.seed)
    model = Decoder(vocab_size, context=args.context).to(args.device)
    hidden, other = [], []
    for name_in_model, parameter in model.named_parameters():
        (hidden if name_in_model.startswith("blocks.") else other).append(parameter)
    optimizer = PretrainingOptimizer([{"params": hidden}, {"params": other, "orthogonal": False}], name)
    batches = [
        DataLoader(split, batch_size=16, shuffle=index == 0, collate_fn=language_batch,
                   generator=torch.Generator().manual_seed(args.seed))
        for index, split in enumerate(chunks)
    ]
    initial_rate = optimizer.param_groups[0]["lr"]
    total_steps = len(batches[0]) * args.epochs
    warmup = max(1, int(total_steps * 0.05))
    step = 0
    validation = []
    for _ in range(args.epochs):
        model.train()
        for tokens, targets in batches[0]:
            tokens, targets = tokens.to(args.device), targets.to(args.device)
            valid = targets != -100
            count = valid.sum().item()
            if name == "sophia" and step % 10 == 0:
                optimizer.zero_grad()
                logits = model(tokens)[0][valid]
                sample = torch.multinomial(logits.detach().softmax(-1), 1).squeeze(1)
                F.cross_entropy(logits, sample).backward()
                optimizer.update_curvature(count)
            optimizer.zero_grad()
            logits = model(tokens)[0]
            (cross_entropy(logits, targets) / count).backward()
            if step < warmup:
                scale = (step + 1) / warmup
            else:
                progress = (step - warmup) / max(1, total_steps - warmup)
                scale = 0.5 * (1 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = initial_rate * scale
            optimizer.step()
            step += 1
        validation.append(evaluate(model, batches[1], args.device))
    return {"optimizer": name, "validation_loss": validation, "test_loss": evaluate(model, batches[2], args.device)}


def main():
    parser = argparse.ArgumentParser(description="Benchmark five optimizers on next-token prediction.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--optimizer", choices=("all", *OPTIMIZERS), default="all")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.context < 1:
        parser.error("epochs and context must be positive")
    torch.set_num_threads(1)
    rows = examples(args.data) if args.data else [
        {"document": row["target"], "text": f'The count is {row["target"]}.'}
        for row in examples(None)
    ]
    splits = split_data(rows, "document", args.seed)
    vocab = vocabulary(row["text"] for row in splits[0])
    chunks = [build_chunks(split, vocab, args.context) for split in splits]
    for name in OPTIMIZERS if args.optimizer == "all" else (args.optimizer,):
        print(json.dumps(run(name, chunks, len(vocab) + 7, args)))


if __name__ == "__main__":
    main()
