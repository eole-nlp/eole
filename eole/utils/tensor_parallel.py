"""Keep generation decisions identical across tensor-parallel ranks."""


def broadcast_from_rank_zero(tensor, parallel_gpu):
    """Share selected tokens/scores, avoiding a full-vocabulary transfer."""
    if parallel_gpu > 1:
        import torch.distributed as dist

        dist.broadcast(tensor, src=0)
    return tensor


def prepare_inference_biases(model, rank):
    """Count replicated row-parallel biases once when summing partial outputs."""
    if rank == 0:
        return
    import torch
    from eole.models.model_saver import TP_ROW_PARALLEL_LAYERS

    with torch.no_grad():
        for module in model.modules():
            if getattr(module, "parallel_gpu", 1) > 1:
                for name in TP_ROW_PARALLEL_LAYERS:
                    bias = getattr(getattr(module, name, None), "bias", None)
                    if bias is not None:
                        bias.zero_()
