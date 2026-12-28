"""Local compensated update for pure low-precision Muon training."""

import torch
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


class KahanMuon(torch.optim.Muon):
    """Use PyTorch's Muon direction and compensate the final low-precision add.

    Keep this adapter isolated until Optimi provides a compensated Muon.
    The compensation has the same dtype, shape and lifetime as the momentum.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - momentum)
                direction = grad.lerp(buf, momentum) if group["nesterov"] else buf
                update = _zeropower_via_newtonschulz(
                    direction, group["ns_coefficients"], group["ns_steps"], group["eps"]
                )
                step_size = _adjust_lr(lr, group["adjust_lr_fn"], param.shape)
                param.mul_(1 - lr * group["weight_decay"])
                if param.dtype not in (torch.float16, torch.bfloat16):
                    param.add_(update, alpha=-step_size)
                    continue

                # Older native Muon checkpoints have momentum but no compensation.
                if "kahan_comp" not in state:
                    state["kahan_comp"] = torch.zeros_like(param)
                comp = state["kahan_comp"]
                comp.add_(update, alpha=-step_size)
                # Reuse the consumed update when it can store the old weights exactly.
                previous = update.copy_(param) if update.dtype == param.dtype else param.clone()
                param.add_(comp)
                comp.add_(previous.sub_(param))
        return loss
