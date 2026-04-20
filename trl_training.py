import os

from datasets import load_from_disk
from trl import SFTConfig, SFTTrainer

MODE = "single"  # "single" or "all"
MODEL = "Llama-1B"  # "Qwen-1B" or "Llama-1B"


training_args = SFTConfig(
    output_dir=f"/sc/projects/sci-aisc/prompt-agnostic-llms/artifacts/trl-{MODE}-{MODEL}",
    report_to="wandb",
    run_name=os.getenv("WANDB_RUN_NAME", f"trl-{MODE}-{MODEL}"),
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=1000,
    save_strategy="steps",
    save_steps=1000,
    per_device_train_batch_size=8,
    num_train_epochs=1,
)

dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/train_trl_{MODE}/")
val_dataset = load_from_disk(f"/sc/projects/sci-aisc/prompt-agnostic-llms/data/full_limited/validation_trl_{MODE}/")

model = "Qwen/Qwen3-1.7B-Base" if MODEL == "Qwen-1B" else "meta-llama/Llama-3.2-1B"

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    eval_dataset=val_dataset,
    args=training_args,
)
trainer.evaluate()
trainer.train()
