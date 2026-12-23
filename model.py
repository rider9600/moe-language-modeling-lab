import torch
from torch import nn
from torch.nn import functional as F


def feed_forward(width, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))


class Experts(nn.Module):
    def __init__(self, width, hidden, count, top_k, shared):
        super().__init__()
        self.top_k = top_k
        self.router = nn.Linear(width, count)
        self.experts = nn.ModuleList(feed_forward(width, hidden) for _ in range(count))
        self.shared = feed_forward(width, hidden) if shared else None

    def inactive_parameter_count(self):
        parameters_per_expert = sum(parameter.numel() for parameter in self.experts[0].parameters())
        return (len(self.experts) - self.top_k) * parameters_per_expert

    def forward(self, x, valid):
        flat = x.flatten(0, 1)
        probabilities = self.router(flat).softmax(-1)
        weights, selected = probabilities.topk(self.top_k, dim=-1)
        if self.top_k > 1:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat) if self.shared is None else self.shared(flat)
        for index, expert in enumerate(self.experts):
            rows, slots = (selected == index).nonzero(as_tuple=True)
            values = expert(flat[rows]) * weights[rows, slots, None]
            output = output.index_add(0, rows, values)
        assignments = F.one_hot(selected, len(self.experts)).float().mean(dim=1)
        mask = valid.flatten()[:, None]
        count = mask.sum().clamp_min(1)
        load = (assignments * mask).sum(0) / count
        importance = (probabilities * mask).sum(0) / count
        balance = len(self.experts) * (load * importance).sum()
        return output.reshape_as(x), balance, assignments.reshape(*x.shape[:2], -1)


class Block(nn.Module):
    def __init__(self, width, variant):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.attention_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.dense = variant == "dense"
        if self.dense:
            self.ffn = feed_forward(width, width * 4)
        else:
            top_k = 2 if variant in ("top2", "active-match") else 1
            shared = variant == "shared"
            hidden = width * 2 if variant == "active-match" else width
            self.ffn = Experts(width, hidden, 3 if shared else 4, top_k, shared)

    def forward(self, x, future, valid):
        h = self.attention_norm(x)
        x = x + self.attention(h, h, h, attn_mask=future, need_weights=False)[0]
        h = self.ffn_norm(x)
        if self.dense:
            return x + self.ffn(h), x.new_zeros(()), None
        update, balance, routing = self.ffn(h, valid)
        return x + update, balance, routing


class Decoder(nn.Module):
    def __init__(self, vocab_size, variant="dense", width=48, depth=2, context=128):
        super().__init__()
        self.tokens = nn.Embedding(vocab_size, width, padding_idx=0)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(Block(width, variant) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)

    def parameter_counts(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        inactive = sum(block.ffn.inactive_parameter_count() for block in self.blocks if not block.dense)
        return {"total": total, "active_per_token": total - inactive}

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.tokens(tokens) + self.positions(positions)
        future = positions[None, :] > positions[:, None]
        penalties, routing = [], []
        for block in self.blocks:
            x, balance, assignments = block(x, future, tokens != 0)
            penalties.append(balance)
            if assignments is not None:
                routing.append(assignments)
        return self.output(self.norm(x)), torch.stack(penalties).mean(), routing
