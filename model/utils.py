import torch


class LowerBoundFunction(torch.autograd.Function):
    """Clamp tensor from below while preserving gradients for values pushed below bound."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, bound: float) -> torch.Tensor:
        index = inputs < bound
        outputs = inputs.clamp(min=bound)
        ctx.save_for_backward(index)
        return outputs

    @staticmethod
    def backward(ctx, grad_outputs: torch.Tensor):
        (index,) = ctx.saved_tensors
        pass_through_if = (
            1
            - (index & (grad_outputs > 0)).to(torch.float)
            - (index & (grad_outputs > 0)).to(torch.float)
        )
        grad_inputs = (
            pass_through_if.to(grad_outputs.device, grad_outputs.dtype) * grad_outputs
        )
        return grad_inputs, None


lower_bound = LowerBoundFunction.apply
