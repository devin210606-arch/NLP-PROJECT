import random
import re
import fitz  # PyMuPDF
import spacy
import torch
from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


BAD_QUESTION_PHRASES = (
    "best title",
    "main idea of the passage",
    "author's purpose",
    "the passage mainly",
    "_ .",
    "__",
)


class QAPipeline:
    def __init__(self, model_dir="Turu67/flan-t5-base-pdf-qa"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.nlp = spacy.load("en_core_web_sm")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2", device=self.device)

    def _is_clean_prose(self, text):
        """Reject code snippets, HTML tags, slide footers, and smashed table rows."""
        if any(sym in text for sym in ["{", "}", ";", "->", "=>", "<", ">", "·", "//", "$", "()"]):
            return False
        words = text.split()
        if not (7 <= len(words) <= 45):
            return False
        alpha_chars = sum(c.isalpha() or c.isspace() for c in text)
        return (alpha_chars / max(len(text), 1)) >= 0.80

    def extract_clean_sentences(self, pdf_bytes):
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        clean_sentences = []
        for page in doc:
            raw = page.get_text("text")
            # Split by line breaks first so slide headers/tables don't merge into prose
            for line in raw.splitlines():
                line = re.sub(r"\s+", " ", line).strip()
                if len(line) < 35:
                    continue
                for sent in self.nlp(line).sents:
                    s_text = sent.text.strip()
                    if self._is_clean_prose(s_text):
                        clean_sentences.append(s_text)
        return clean_sentences

    def extract_candidate_spans(self, sentence):
        doc = self.nlp(sentence)
        candidates = []
        for np in doc.noun_chunks:
            clean = np.text.strip()
            words = clean.split()
            if 1 <= len(words) <= 4 and 3 <= len(clean) <= 35:
                if clean.lower() not in {"it", "they", "this", "that", "which", "we", "you"}:
                    candidates.append(clean)
        for ent in doc.ents:
            clean = ent.text.strip()
            if 2 <= len(clean) <= 35 and clean.isalpha():
                candidates.append(clean)

        seen = set()
        unique = []
        for ans in candidates:
            key = ans.lower()
            if key not in seen and re.search(rf"\b{re.escape(ans)}\b", sentence, re.IGNORECASE):
                seen.add(key)
                unique.append(ans)
        return unique

    def _is_valid_question(self, q_text, ans):
        low = q_text.lower()
        if any(bad in low for bad in BAD_QUESTION_PHRASES):
            return False
        if ans.lower() in low:
            return False
        return len(q_text.split()) >= 5 and q_text.endswith("?")

    def generate_quiz(self, pdf_bytes, num_questions=6, q_format="Mixed"):
        sentences = self.extract_clean_sentences(pdf_bytes)
        if not sentences:
            return [], ""

        # Group nearby clean sentences into small context windows
        pool = []
        for idx, sent in enumerate(sentences):
            window = " ".join(sentences[max(0, idx - 1) : min(len(sentences), idx + 2)])
            for ans in self.extract_candidate_spans(sent):
                pool.append((window, ans, sent))

        random.shuffle(pool)
        quiz = []
        used_questions = set()
        used_sentences = set()

        formats_cycle = (
            ["MCQ", "Fill-in-the-Blank", "Short Answer"]
            if q_format == "Mixed"
            else [q_format]
        )

        for window, ans, sent in pool:
            if len(quiz) >= num_questions:
                break
            if sent in used_sentences:
                continue

            target_type = formats_cycle[len(quiz) % len(formats_cycle)]

            if target_type == "Fill-in-the-Blank":
                pattern = re.compile(rf"\b{re.escape(ans)}\b", re.IGNORECASE)
                blanked = pattern.sub("______", sent, count=1)
                if blanked != sent and blanked.lower() not in used_questions:
                    used_questions.add(blanked.lower())
                    used_sentences.add(sent)
                    quiz.append({
                        "type": "Fill-in-the-Blank",
                        "question": blanked,
                        "answer": ans,
                        "options": [],
                        "context": window,
                    })

            elif target_type == "Short Answer":
                prompt = f"generate qa: <hl> {ans} <hl> {window}"
                raw = self._infer(prompt)
                if self._is_valid_question(raw, ans) and raw.lower() not in used_questions:
                    used_questions.add(raw.lower())
                    used_sentences.add(sent)
                    quiz.append({
                        "type": "Short Answer",
                        "question": raw,
                        "answer": ans,
                        "options": [],
                        "context": window,
                    })

            elif target_type == "MCQ":
                prompt = f"generate mcq: <hl> {ans} <hl> {window}"
                raw = self._infer(prompt)
                parts = [p.strip() for p in raw.split("|") if p.strip()]
                if len(parts) >= 4:
                    question_text = parts[0]
                    distractors = list(dict.fromkeys([
                        d for d in parts[1:4]
                        if d.lower() != ans.lower()
                        and not any(sym in d for sym in ["<", ">", "{", "}", "_"])
                    ]))
                    if (
                        len(distractors) == 3
                        and self._is_valid_question(question_text, ans)
                        and question_text.lower() not in used_questions
                    ):
                        used_questions.add(question_text.lower())
                        used_sentences.add(sent)
                        options = distractors + [ans]
                        random.shuffle(options)
                        quiz.append({
                            "type": "MCQ",
                            "question": question_text,
                            "answer": ans,
                            "options": options,
                            "context": window,
                        })

        return quiz, " ".join(sentences)

    def _infer(self, prompt):
        encoded = self.tokenizer(
            prompt, max_length=256, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **encoded, max_new_tokens=96, num_beams=3, no_repeat_ngram_size=2
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()

    def grade_fitb(self, user_answer, reference_answer):
        """Exact / near-exact term matching for Fill-in-the-Blank."""
        if not user_answer or not user_answer.strip():
            return {"status": "wrong", "score": 0, "message": f"No answer submitted. Correct term: **{reference_answer}**"}

        u = re.sub(r"[^\w\s]", "", user_answer.strip().lower())
        r = re.sub(r"[^\w\s]", "", reference_answer.strip().lower())
        ratio = SequenceMatcher(None, u, r).ratio()

        if u == r or ratio >= 0.85:
            return {"status": "correct", "score": 5, "message": f"Correct! (**{reference_answer}**)"}
        return {"status": "wrong", "score": 0, "message": f"Incorrect. Expected: **{reference_answer}**"}

    def grade_short_answer(self, user_answer, reference_answer):
        """Semantic similarity + key concept overlap for Short Answer."""
        if not user_answer or not user_answer.strip():
            return {
                "status": "wrong",
                "score": 0,
                "similarity": 0.0,
                "concept_overlap": 0.0,
                "message": f"No answer submitted. Expected answer: **{reference_answer}**",
            }

        emb = self.embedder.encode([user_answer.strip(), reference_answer.strip()], convert_to_tensor=True)
        sem_sim = max(0.0, float(util.cos_sim(emb[0], emb[1]).item()))

        ref_tokens = {t.lemma_.lower() for t in self.nlp(reference_answer) if not t.is_stop and t.is_alpha}
        usr_tokens = {t.lemma_.lower() for t in self.nlp(user_answer) if not t.is_stop and t.is_alpha}
        overlap = len(ref_tokens & usr_tokens) / len(ref_tokens) if ref_tokens else sem_sim

        combined = 0.7 * sem_sim + 0.3 * overlap
        rubric_score = round(combined * 5)

        if rubric_score >= 4:
            status = "correct"
            msg = f"Correct! Strong match with expected answer (**{reference_answer}**)."
        elif rubric_score >= 2:
            status = "partial"
            msg = f"Partially Correct. Key concept expected: **{reference_answer}**"
        else:
            status = "wrong"
            msg = f"Incorrect. Expected answer: **{reference_answer}**"

        return {
            "status": status,
            "score": rubric_score,
            "similarity": round(sem_sim, 3),
            "concept_overlap": round(overlap, 3),
            "message": msg,
        }