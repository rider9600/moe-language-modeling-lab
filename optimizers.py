import torch
from torch.optim import Optimizer


OPTIMIZERS = ("adamw", "nadamw", "lion", "muon", "sophia")
LEARNING_RATES = dict(zip(OPTIMIZERS, (0.003, 0.003, 0.001, 0.003, 0.001)))


def orthogonalize(matrix, iterations=5):
    # Newton–Schulz polar-factor iteration on the smaller Gram matrix.
    transposed = matrix.size(0) > matrix.size(1)
    x = matrix.float().T if transposed else matrix.float()
    x = x / x.norm().clamp_min(1e-8)
    for _ in range(iterations):
        x = 1.5 * x - 0.5 * ((x @ x.T) @ x)
    return (x.T if transposed else x).to(matrix.dtype)


class PretrainingOptimizer(Optimizer):
    def __init__(self, parameters, algorithm, lr=None, weight_decay=0.01):
        if algorithm not in OPTIMIZERS:
            raise ValueError(f"Unknown optimizer: {algorithm}")
        if lr is None:
            lr = LEARNING_RATES[algorithm]
        super().__init__(parameters, dict(lr=lr, weight_decay=weight_decay))
        self.algorithm = algorithm

    @torch.no_grad()
    def update_curvature(self, token_count):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                curvature = state.setdefault("curvature", torch.zeros_like(parameter))
                curvature.mul_(0.99).addcmul_(parameter.grad, parameter.grad, value=0.01 * token_count)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            rate = group["lr"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                state = self.state[parameter]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(parameter)
                momentum = state["momentum"]
                if self.algorithm == "lion":
                    update = momentum.lerp(gradient, 0.1).sign()
                    momentum.lerp_(gradient, 0.01)
                elif self.algorithm == "muon" and parameter.ndim == 2 and group.get("orthogonal", True):
                    momentum.mul_(0.95).add_(gradient)
                    update = orthogonalize(gradient + 0.95 * momentum)
                    update = update * max(1.0, parameter.size(0) / parameter.size(1)) ** 0.5
                elif self.algorithm == "sophia":
                    if "curvature" not in state:
                        state["curvature"] = torch.zeros_like(parameter)
                    momentum.lerp_(gradient, 0.035)
                    update = (momentum / (0.04 * state["curvature"] + 1e-8)).clamp(-1, 1)
                else:
                    state["step"] = state.get("step", 0) + 1
                    step = state["step"]
                    if "variance" not in state:
                        state["variance"] = torch.zeros_like(parameter)
                    variance = state["variance"]
                    variance.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
                    momentum.lerp_(gradient, 0.1)
                    numerator = momentum / (1 - 0.9 ** step)
                    if self.algorithm == "nadamw":
                        numerator = 0.9 * momentum / (1 - 0.9 ** (step + 1))
                        numerator = numerator + 0.1 * gradient / (1 - 0.9 ** step)
                    update = numerator / ((variance / (1 - 0.999 ** step)).sqrt() + 1e-8)
                parameter.mul_(1 - rate * group["weight_decay"]).add_(update, alpha=-rate)
