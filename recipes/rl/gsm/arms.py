import sys
import yaml
from pathlib import Path

d = Path(sys.argv[1])
for name in ["sft", "filtered", "grpo", "mixed"]:
    cfg = yaml.safe_load((d / "warm.yaml").read_text())
    cfg["data"]["train"]["path_src"] = str(d / ("filtered.jsonl" if name == "filtered" else "extra.jsonl"))
    cfg.update(seed=11, report_every=1)
    t = cfg["training"]
    t.update(
        train_from=str(d / "warm/step_375"),
        model_path=str(d / name),
        batch_size=4,
        bucket_size=64,
        bucket_size_init=64,
        train_steps=16,
        save_checkpoint_steps=16,
        valid_steps=100,
        learning_rate=2e-6,
    )
    if name in ["grpo", "mixed"]:
        t.update(
            rl_algorithm="grpo",
            rl_num_rollouts=4,
            rl_rollout_batch_size=4,
            rl_score_batch_size=4,
            rl_gen_max_length=96,
            rl_kl_coef=0.0,
            rl_reward_metric="MATH",
            rl_sft_coef=0.1 if name == "mixed" else 0.0,
        )
    (d / f"{name}.yaml").write_text(yaml.safe_dump(cfg))
