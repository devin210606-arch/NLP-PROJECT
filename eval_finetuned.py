import json
import torch
import evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from baseline import prepare_validation_data, NUM_SAMPLES, BATCH_SIZE

MODEL_DIR = "./saved_model"


def run_finetuned_eval():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    inputs, references = prepare_validation_data(NUM_SAMPLES)
    predictions = []

    for i in range(0, len(inputs), BATCH_SIZE):
        batch = inputs[i : i + BATCH_SIZE]
        encoded = tokenizer(
            batch, max_length=256, truncation=True, padding=True, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(**encoded, max_new_tokens=96, num_beams=2)

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        # Extract only the question part before '|' for MCQ outputs
        cleaned = [pred.split("|")[0].strip() for pred in decoded]
        predictions.extend(cleaned)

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
        "model": "flan-t5-base (fine-tuned on SQuAD v2.0 + RACE)",
        "num_samples": len(inputs),
        "BLEU": round(bleu_res["bleu"], 4),
        "ROUGE-L": round(rouge_res["rougeL"], 4),
        "BERTScore_F1": round(sum(bert_res["f1"]) / len(bert_res["f1"]), 4),
        "sample_outputs": [
            {"input": inputs[j], "reference": references[j], "predicted": predictions[j]}
            for j in range(5)
        ],
    }

    with open("finetuned_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n--- Fine-Tuned Evaluation Complete ---")
    print(f"BLEU:         {summary['BLEU']}")
    print(f"ROUGE-L:      {summary['ROUGE-L']}")
    print(f"BERTScore F1: {summary['BERTScore_F1']}")


if __name__ == "__main__":
    run_finetuned_eval()