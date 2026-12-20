# Do you support multi-GPU?

Yes. EOLE supports two distributed modes: **data parallelism** and **tensor parallelism**.

## Configuration

Use `CUDA_VISIBLE_DEVICES` to select visible GPUs when needed.

For example, after `export CUDA_VISIBLE_DEVICES=1,3`, those two physical GPUs
are visible as local devices 0 and 1. Set both `world_size` and `gpu_ranks`:

```yaml
training:
  world_size: 2
  gpu_ranks: [0, 1]
```

## Data Parallelism

The default mode (`parallel_mode: data_parallel`) replicates the model across GPUs and splits the data. This is well-suited for training.

## Tensor Parallelism

Tensor parallelism (`parallel_mode: tensor_parallel`) splits the model tensors across GPUs. This is useful when a single model is too large to fit on one GPU, and is supported for both training and inference.

```yaml
training:
  world_size: 2
  gpu_ranks: [0, 1]
  parallel_mode: tensor_parallel
```

## Multi-node Training

For multi-node distributed training, configure `master_ip` and `master_port`:

* Node 1: `world_size: 4`, `gpu_ranks: [0, 1]`
* Node 2: `world_size: 4`, `gpu_ranks: [2, 3]`

The second node maps local devices 0 and 1 to global ranks 2 and 3.
Data-parallel training uses those global ranks to select distinct input
partitions. All hosts must agree on the world size and have access to the
training data and checkpoint directory. Rank zero publishes checkpoints.

Use `training.accum_count: [2]` to accumulate two batches per update and
reduce inter-node communication.

If you use a regular network card (1 Gbps) then we suggest using a higher `accum_count` to minimize inter-node communication.


Launch training on each node with matching rendezvous settings and distinct global
ranks. Each host maps its assigned ranks to its local visible devices.
Prediction uses top-level `world_size`, `gpu_ranks`, and `parallel_mode`, while
training nests those fields under `training:`. Native MTP currently requires a
single sequence on one GPU; do not infer tensor-parallel MTP support from this page.
