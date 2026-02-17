import torch


def decode_with_truncation(tokenizer, token_ids: list[int]) -> str:
    """
    Decode token IDs with EOS or EOT truncation for compatibility with all tokenizers.
    """
    if tokenizer.eos_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eos_id)]
    elif tokenizer.eot_id in token_ids:
        token_ids = token_ids[: token_ids.index(tokenizer.eot_id)]
    return tokenizer.decode(token_ids)


def populate_sample_table(
    tokenizer,
    global_step: int,
    predictions: torch.Tensor,
    template_name: str,
    prompts: torch.Tensor,
    pred_texts: list[str],
    label_texts: list[str],
) -> list[tuple[int, str, str, str, str, str]]:
    """
    Generates the data for the sample table. We return a list of table rows.
    """
    # We want to include special tokens in the predictions
    reversed_special_tokens = {v: k for k, v in tokenizer.special_tokens.items()}
    prompt_texts = [tokenizer.decode(prompt.tolist()) for prompt in prompts]
    pred_text_with_st = [
        "".join(
            (
                tokenizer.decode([p])
                if tokenizer.decode([p]) != ""
                else reversed_special_tokens[
                    p.item() if isinstance(p, torch.Tensor) else p
                ]
            )
            for p in prediction
        )
        for prediction in predictions
    ]

    return [
        (global_step, template_name, prompt, pred, pred_with_st, label)
        for prompt, pred, pred_with_st, label in zip(
            prompt_texts, pred_texts, pred_text_with_st, label_texts
        )
    ]


def make_sanity_check(
    prompts: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    predictions: torch.Tensor,
    generator,
    tokenizer,
):
    def _assertion(pred_1, pred_2, msg):
        if not (pred_1 == pred_2).all():
            for i, pred in enumerate(pred_1):
                if not (pred == pred_2[i]).all():
                    raise ValueError(f"{msg} at index {i}: {pred_1[i]} != {pred_2[i]}")

    # We generate the predictions again to ensure determinism
    predictions_again = generator.generate(
        prompts=prompts,
        attention_mask=attention_mask,
        max_new_tokens=labels.shape[1],
    )

    _assertion(
        predictions,
        predictions_again,
        "Predictions with position_ids differ from the original",
    )
    # Check if position_ids make a difference
    predictions_no_pids = generator.generate(
        prompts=prompts,
        attention_mask=attention_mask,
        max_new_tokens=labels.shape[1],
    )
    _assertion(
        predictions,
        predictions_no_pids,
        "Predictions with position_ids differ from the original without position_ids",
    )

    # We generate unbatched predictions to enusre our batching does not change anything
    individual_predictions = []
    for i, prompt in enumerate(prompts):
        individual_predictions.append(
            generator.generate(
                prompts=prompt.unsqueeze(0),
                attention_mask=attention_mask[i].unsqueeze(0),
                max_new_tokens=labels.shape[1],
            )
        )
    # Make one tensor through stacking and padding
    padded = torch.stack(
        [
            torch.nn.functional.pad(
                t, (0, labels.shape[1] - t.shape[1]), value=tokenizer.eos_id
            )
            for t in individual_predictions
        ]
    ).squeeze(1)

    individual_predictions = []
    for prompt in prompts:
        prompt = prompt[prompt.ne(tokenizer.pad_id)].unsqueeze(0)
        attention_mask = torch.ones_like(prompt, dtype=torch.long)
        individual_predictions.append(
            generator.generate(
                prompts=prompt,
                attention_mask=attention_mask,
                max_new_tokens=labels.shape[1],
            )
        )

    # Make one tensor through stacking and padding
    non_padded = torch.stack(
        [
            torch.nn.functional.pad(
                t, (0, labels.shape[1] - t.shape[1]), value=tokenizer.eos_id
            )
            for t in individual_predictions
        ]
    ).squeeze(1)

    _assertion(
        padded,
        non_padded,
        "Unbatched prediction with padding differ from unbatched predictions without padding",
    )
    _assertion(
        predictions,
        non_padded,
        "Batched predictions differ from the unbatched predcitions without padding",
    )
