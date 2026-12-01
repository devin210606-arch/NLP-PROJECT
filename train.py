import json
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)

MODEL_NAME = "google/flan-t5-base"
OUTPUT_DIR = "./saved_model"
SQUAD_TRAIN_SIZE = 4000
RACE_TRAIN_SIZE = 4000
VAL_SIZE = 300


def build_datasets():
    # 1. SQuAD v2.0 (Short Answer pairs)
    squad_raw = load_dataset("rajpurkar/squad_v2")
    squad_train = (
        squad_raw["train"]
        .filter(lambda x: len(x["answers"]["text"]) > 0)
        .shuffle(seed=42)
        .select(range(SQUAD_TRAIN_SIZE))
    )
    squad_val = (
        squad_raw["validation"]
        .filter(lambda x: len(x["answers"]["text"]) > 0)
        .select(range(VAL_SIZE))
    )

    def format_squad(row):
        ans = row["answers"]["text"][0]
        return {
            "input_text": f"generate qa: <hl> {ans} <hl> {row['context']}",
            "target_text": row["question"],
        }

    squad_train_fmt = squad_train.map(
        format_squad, remove_columns=squad_train.column_names
    )
    squad_val_fmt = squad_val.map(format_squad, remove_columns=squad_val.column_names)

    # 2. RACE (MCQ + 3 distractors)
    race_raw = load_dataset("ehovy/race", "all")
    race_train = race_raw["train"].shuffle(seed=42).select(range(RACE_TRAIN_SIZE))
    race_val = race_raw["validation"].select(range(VAL_SIZE))
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}

    def format_race(row):
        ans_idx = letter_to_idx[row["answer"]]
        options = row["options"]
        correct_ans = options[ans_idx]
        distractors = [opt for i, opt in enumerate(options) if i != ans_idx]
        target = f"{row['question']} | " + " | ".join(distractors)
        return {
            "input_text": f"generate mcq: <hl> {correct_ans} <hl> {row['article']}",
            "target_text": target,
        }

    race_train_fmt = race_train.map(
        format_race, remove_columns=race_train.column_names
    )
    race_val_fmt = race_val.map(format_race, remove_columns=race_val.column_names)

    train_dataset = concatenate_datasets([squad_train_fmt, race_train_fmt]).shuffle(
        seed=42
    )
    val_dataset = concatenate_datasets([squad_val_fmt, race_val_fmt])
    return train_dataset, val_dataset


def main():
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | bf16: {use_bf16}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    train_dataset, val_dataset = build_datasets()

    def tokenize_fn(batch):
        model_inputs = tokenizer(
            batch["input_text"], max_length=256, truncation=True
        )
        labels = tokenizer(
            text_target=batch["target_text"], max_length=96, truncation=True
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_train = train_dataset.map(
        tokenize_fn, batched=True, remove_columns=["input_text", "target_text"]
    )
    tokenized_val = val_dataset.map(
        tokenize_fn, batched=True, remove_columns=["input_text", "target_text"]
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, pad_to_multiple_of=8)

    training_args = Seq2SeqTrainingArguments(
        output_dir="./checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=1e-4,
        warmup_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=2,
        weight_decay=0.01,
        save_total_limit=1,
        load_best_model_at_end=True,
        logging_steps=50,
        bf16=use_bf16,
        fp16=False,
        dataloader_pin_memory=True,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open("training_log.json", "w", encoding="utf-8") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    print(f"\nTraining complete! Model saved to {OUTPUT_DIR} and logs to training_log.json")


if __name__ == "__main__":
    main()