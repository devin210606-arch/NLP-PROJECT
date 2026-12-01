import json
import streamlit as st
from pipeline import QAPipeline

st.set_page_config(page_title="PDF Question-Answer Generator", layout="wide")
st.title("PDF Question-Answer Generator for Educators & Learners")


@st.cache_resource
def load_pipeline():
    return QAPipeline("Turu67/flan-t5-base-pdf-qa")


qa_pipe = load_pipeline()

import io
from docx import Document

def build_docx(quiz):
    doc = Document()
    doc.add_heading("Generated Quiz & Educator Answer Key", level=1)
    for i, item in enumerate(quiz, 1):
        doc.add_paragraph(f"Q{i} [{item['type']}]: {item['question']}", style="List Number")
        if item["options"]:
            for opt in item["options"]:
                doc.add_paragraph(f"   • {opt}")
        ans_p = doc.add_paragraph()
        ans_p.add_run(f"Grounded Answer: {item['answer']}").bold = True
        ctx_p = doc.add_paragraph()
        ctx_p.add_run(f"Source Context: {item['context']}").italic = True
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()

with st.sidebar:
    st.header("Quiz Settings")
    uploaded_pdf = st.file_uploader("Upload Study Material (PDF)", type=["pdf"])
    num_q = st.slider("Number of Questions", min_value=3, max_value=15, value=6)
    q_format = st.selectbox("Question Format", ["Mixed", "MCQ", "Fill-in-the-Blank", "Short Answer"])
    mode = st.radio("View Mode", ["Learner Quiz Mode", "Educator Answer Key & Export"])
    generate_btn = st.button("Generate Questions", type="primary", use_container_width=True)

if uploaded_pdf and generate_btn:
    with st.spinner("Extracting clean text from PDF and generating grounded questions..."):
        quiz, full_text = qa_pipe.generate_quiz(uploaded_pdf.read(), num_questions=num_q, q_format=q_format)
        st.session_state["quiz"] = quiz
        st.session_state["full_text"] = full_text
        st.session_state["submitted"] = False
        for key in list(st.session_state.keys()):
            if key.startswith("ans_"):
                del st.session_state[key]

if "quiz" not in st.session_state:
    st.info("Upload a PDF on the left sidebar and click **Generate Questions** to start.")
else:
    quiz = st.session_state["quiz"]
    if not quiz:
        st.warning("Could not extract enough clean prose sentences from this PDF. Try a lecture PDF with paragraph explanations.")
    elif mode == "Educator Answer Key & Export":
        st.subheader(f"Generated Question Bank ({len(quiz)} items)")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download Answer Key (Word .docx)",
                data=build_docx(quiz),
                file_name="generated_quiz.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        with col2:
            st.download_button(
                "Download LMS Question Bank (.json)",
                data=json.dumps(quiz, indent=2),
                file_name="generated_quiz.json",
                mime="application/json",
                use_container_width=True,
            )

        for i, item in enumerate(quiz, 1):
            with st.container(border=True):
                st.markdown(f"**Q{i} [{item['type']}]:** {item['question']}")
                if item["options"]:
                    st.write("**Options:**", item["options"])
                st.success(f"**Grounded Answer:** {item['answer']}")
                st.caption(f"Source Context: {item['context']}")
    else:
        st.subheader("Interactive Quiz")
        submitted = st.session_state.get("submitted", False)
        total_pts = 0
        max_pts = len(quiz) * 5

        for i, item in enumerate(quiz):
            with st.container(border=True):
                st.markdown(f"**{i + 1}. [{item['type']}]** {item['question']}")

                if item["type"] == "MCQ":
                    user_ans = st.radio(
                        "Choose an answer:",
                        item["options"],
                        key=f"ans_{i}",
                        index=None,
                        disabled=submitted,
                    )
                else:
                    user_ans = st.text_input(
                        "Your answer:",
                        key=f"ans_{i}",
                        placeholder="Type your answer here...",
                        disabled=submitted,
                    )

                if submitted:
                    if item["type"] == "MCQ":
                        if user_ans == item["answer"]:
                            total_pts += 5
                            st.success(f"✅ Correct! (5/5) — **{item['answer']}**")
                        elif user_ans is None:
                            st.error(f"❌ Wrong (0/5) — No option selected. Correct answer: **{item['answer']}**")
                        else:
                            st.error(f"❌ Wrong (0/5) — You chose *{user_ans}*. Correct answer: **{item['answer']}**")

                    elif item["type"] == "Fill-in-the-Blank":
                        res = qa_pipe.grade_fitb(user_ans, item["answer"])
                        total_pts += res["score"]
                        if res["status"] == "correct":
                            st.success(f"✅ {res['message']} (5/5)")
                        else:
                            st.error(f"❌ {res['message']} (0/5)")

                    else:  # Short Answer
                        res = qa_pipe.grade_short_answer(user_ans, item["answer"])
                        total_pts += res["score"]
                        if res["status"] == "correct":
                            st.success(f"✅ {res['message']} ({res['score']}/5)")
                        elif res["status"] == "partial":
                            st.warning(f"🟡 {res['message']} ({res['score']}/5)")
                        else:
                            st.error(f"❌ {res['message']} ({res['score']}/5)")
                        st.caption(
                            f"NLP Rubric Breakdown — Semantic Similarity: {res['similarity']:.0%} | "
                            f"Key Concept Overlap: {res['concept_overlap']:.0%}"
                        )

        col1, col2 = st.columns([1, 4])
        with col1:
            if not submitted:
                if st.button("Submit & Grade Quiz", type="primary", use_container_width=True):
                    st.session_state["submitted"] = True
                    st.rerun()
            else:
                if st.button("Retake Quiz", use_container_width=True):
                    st.session_state["submitted"] = False
                    for key in list(st.session_state.keys()):
                        if key.startswith("ans_"):
                            del st.session_state[key]
                    st.rerun()

        if submitted:
            pct = round((total_pts / max_pts) * 100) if max_pts else 0
            st.divider()
            st.metric("Final Score", f"{total_pts} / {max_pts} pts ({pct}%)")