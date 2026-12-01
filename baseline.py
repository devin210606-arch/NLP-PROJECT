import json
import torch
import evaluate
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"
NUM_SAMPLES = 200  # 200 per dataset = 400 total validation samples
BATCH_SIZE = 16


def prepare_validation_data(num_samples=200):
    inputs, references = [], []

    # 1. Load answerable SQuAD v2.0 validation pairs (Short Answer format)
    squad = load_dataset("rajpurkar/squad_v2", split="validation")
    squad_answerable = squad.filter(lambda x: len(x["answers"]["text"]) > 0).select(
        range(num_samples)
    )

    for row in squad_answerable:
        ans = row["answers"]["text"][0]
        ctx = row["context"]
        inputs.append(f"generate qa: <hl> {ans} <hl> {ctx}")
        references.append(row["question"])

    # 2. Load RACE test pairs (MCQ format)
    race = load_dataset("ehovy/race", "all", split="test").select(range(num_samples))
    letter_to_idx = {"A": 0, "B": 1, "C": 2, "D": 3}

    for row in race:
        ans_idx = letter_to_idx[row["answer"]]
        ans = row["options"][ans_idx]
        ctx = row["article"]
        inputs.append(f"generate mcq: <hl> {ans} <hl> {ctx}")
        references.append(row["question"])

    return inputs, references


def run_baseline():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running baseline on device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    inputs, references = prepare_validation_data(NUM_SAMPLES)
    predictions = []

    for i in range(0, len(inputs), BATCH_SIZE):
        batch = inputs[i : i + BATCH_SIZE]
        encoded = tokenizer(
            batch, max_length=512, truncation=True, padding=True, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(**encoded, max_new_tokens=64, num_beams=2)

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend(decoded)
        print(f"Processed {min(i + BATCH_SIZE, len(inputs))}/{len(inputs)} samples")

    # Compute automatic metrics
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    bleu_res = bleu.compute(
        predictions=predictions, references=[[ref] for ref in references]
    )
    rouge_res = rouge.compute(predictions=predictions, references=references)
    bert_res = bertscore.compute(
        predictions=predictions, references=references, lang="en"
    )

    summary = {
        "model": f"{MODEL_NAME} (zero-shot baseline)",
        "num_samples": len(inputs),
        "BLEU": round(bleu_res["bleu"], 4),
        "ROUGE-L": round(rouge_res["rougeL"], 4),
        "BERTScore_F1": round(sum(bert_res["f1"]) / len(bert_res["f1"]), 4),
        "sample_outputs": [
            {"input": inputs[j], "reference": references[j], "predicted": predictions[j]}
            for j in range(5)
        ],
    }

    with open("baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n--- Baseline Evaluation Complete ---")
    print(f"BLEU:         {summary['BLEU']}")
    print(f"ROUGE-L:      {summary['ROUGE-L']}")
    print(f"BERTScore F1: {summary['BERTScore_F1']}")


if __name__ == "__main__":
    run_baseline()