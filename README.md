# PDF Question-Answer Generator for Educators & Learners

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Turu67%2Fflan--t5--base--pdf--qa-yellow)](https://huggingface.co/Turu67/flan-t5-base-pdf-qa)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

An end-to-end Natural Language Processing (NLP) application that transforms study material PDFs into grounded assessments—supporting **Multiple-Choice Questions (with distractors)**, **Fill-in-the-Blank**, and **Short-Answer** items—paired with automated semantic rubric grading and educator export tools.

Developed as the Final Project for **COMP6885001 – Natural Language Processing** at **Bina Nusantara University (BINUS University)**.

---

## Key Features

- **Grounded PDF Ingestion & Prose Filtering:** Extracts text via `PyMuPDF` and uses `spaCy` sentence segmentation with heuristic filters to strip out raw code snippets, HTML tags, and slide table artifacts before generation.
- **Answer-Aware Multitask Question Generation:** Fine-tuned [`Turu67/flan-t5-base-pdf-qa`](https://huggingface.co/Turu67/flan-t5-base-pdf-qa) using highlighted answer spans (`<hl> answer <hl> context`) to ensure every generated question is strictly anchored to facts inside the uploaded PDF.
- **Three Question Formats:**
  - **Multiple-Choice (MCQ):** Generates a question plus 3 plausible distractors learned from the RACE reading comprehension corpus.
  - **Fill-in-the-Blank (FITB):** Masks key noun phrases/entities in clean source sentences with fuzzy string-matching evaluation.
  - **Short Answer:** Generates open-ended comprehension questions grounded in extracted spans.
- **Automated NLP Rubric Grading (0–5 Scale):** Evaluates learner short-answer submissions by combining **`all-MiniLM-L6-v2`** cosine semantic similarity (70%) and **`spaCy`** lemmatized key-concept overlap (30%).
- **Dual Modes (Learner & Educator):**
  - **Learner Quiz Mode:** Interactive quiz interface with instant per-question feedback (`Correct`, `Partially Correct`, `Incorrect`) and rubric breakdown.
  - **Educator Answer Key & Export:** Displays full source contexts and exports ready-to-print **Microsoft Word (`.docx`)** answer keys or structured **JSON** question banks for LMS integration.

---

## System Pipeline

```text
[Uploaded PDF]
      │
      ▼  PyMuPDF + Heuristic Prose Filter
[Clean Sentences & Context Windows]
      │
      ▼  spaCy (en_core_web_sm) NER & Noun-Chunk Extraction
[Grounded Answer Spans]
      │
      ├──► Fill-in-the-Blank ──► Deterministic Span Masking
      │
      └──► MCQ & Short Answer ──► Fine-Tuned FLAN-T5-Base (Hugging Face Hub)
                                        │
                        ┌───────────────┴───────────────┐
                        ▼                               ▼
             [Learner Quiz Mode]           [Educator Answer Key Mode]
       MiniLM + spaCy Rubric Scorer (0–5)    Export .docx / .json
```

---

## Model & Training Summary

- **Base Architecture:** `google/flan-t5-base` (250M parameters, Sequence-to-Sequence Transformer)
- **Training Datasets:** 8,000 balanced multitask examples (**4,000** answerable pairs from `rajpurkar/squad_v2` using `generate qa:` + **4,000** MCQ/distractor pairs from `ehovy/race` using `generate mcq:`)
- **Training Setup:** 2 epochs, `bf16` mixed precision, learning rate `1e-4` with linear warmup, achieving a final validation loss of **`1.8406`**.
- **Pretrained Weights:** Hosted publicly on Hugging Face at [`Turu67/flan-t5-base-pdf-qa`](https://huggingface.co/Turu67/flan-t5-base-pdf-qa).

### Evaluation Benchmark (400 Validation Samples: 200 SQuAD v2.0 + 200 RACE)

| Model Configuration | Eval Loss | BLEU | ROUGE-L | BERTScore F1 |
| :--- | :---: | :---: | :---: | :---: |
| `google/flan-t5-base` (Zero-Shot Baseline) | — | `0.0118` | `0.0932` | `0.8294` |
| `Turu67/flan-t5-base-pdf-qa` (Fine-Tuned) | `1.8406` | `0.1573` | `0.3852` | `0.9054` |
---

## Repository Structure

```text
├── app.py                  # Streamlit web application (Learner & Educator modes + .docx/.json export)
├── pipeline.py             # Core NLP pipeline (PDF extraction, spaCy span selection, FLAN-T5 inference, rubric scorer)
├── train.py                # Multitask fine-tuning script for FLAN-T5-Base on SQuAD v2.0 & RACE
├── baseline.py             # Zero-shot evaluation script for pre-fine-tuning benchmark
├── eval_finetuned.py       # Post-fine-tuning evaluation script (BLEU, ROUGE-L, BERTScore)
├── baseline_results.json   # Recorded zero-shot baseline metrics and sample outputs
├── training_log.json       # Epoch-by-epoch training and validation loss history
├── requirements.txt        # Python dependencies
└── .gitignore              # Excludes virtual environments, checkpoints, and local model weights
```

---

## Local Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone <YOUR_GITHUB_REPO_URL>
   cd <YOUR_REPO_FOLDER>
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   The app will automatically download the fine-tuned weights from `Turu67/flan-t5-base-pdf-qa` on first launch and open at `http://localhost:8501`.

---

## Team Members (BINUS University)

| Name | Student ID (NIM) |
| :--- | :---: |
| Daniel Amarta | 2802500524 |
| Devin Farrell | 2802525792 |
| Navizar Maestiano Lubis | 2802546765 |
| Nicholas Marcello Cikal Laksono | 2802513810 |
| Kevin Marvin | 2802531366 |