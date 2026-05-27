
import streamlit as st
import sqlite3
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DB_PATH = "examguard_ai.db"


# -----------------------------
# Database
# -----------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        course TEXT,
        question TEXT NOT NULL,
        model_answer TEXT NOT NULL,
        total_marks INTEGER DEFAULT 10,
        keywords TEXT,
        rubric TEXT,
        created_at TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS evaluations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question_id INTEGER,
        student_name TEXT,
        student_answer TEXT,
        final_score REAL,
        similarity_score REAL,
        keyword_score REAL,
        structure_score REAL,
        feedback TEXT,
        missing_keywords TEXT,
        created_at TEXT,
        FOREIGN KEY(question_id) REFERENCES questions(id)
    )
    """)

    conn.commit()
    conn.close()


def add_question(course, question, model_answer, total_marks, keywords, rubric):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    INSERT INTO questions
    (course, question, model_answer, total_marks, keywords, rubric, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        course,
        question,
        model_answer,
        total_marks,
        json.dumps(keywords, ensure_ascii=False),
        json.dumps(rubric, ensure_ascii=False),
        datetime.now().isoformat(timespec="seconds")
    ))
    conn.commit()
    conn.close()


def get_questions():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM questions ORDER BY id DESC", conn)
    conn.close()
    return df


def save_evaluation(question_id, student_name, student_answer, result):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    INSERT INTO evaluations
    (question_id, student_name, student_answer, final_score, similarity_score,
     keyword_score, structure_score, feedback, missing_keywords, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        question_id,
        student_name,
        student_answer,
        result["final_score"],
        result["similarity_score"],
        result["keyword_score"],
        result["structure_score"],
        result["feedback"],
        json.dumps(result["missing_keywords"], ensure_ascii=False),
        datetime.now().isoformat(timespec="seconds")
    ))
    conn.commit()
    conn.close()


def get_evaluations():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT e.id, e.student_name, q.course, q.question, e.final_score,
               e.similarity_score, e.keyword_score, e.structure_score,
               e.feedback, e.created_at
        FROM evaluations e
        JOIN questions q ON e.question_id = q.id
        ORDER BY e.id DESC
    """, conn)
    conn.close()
    return df


# -----------------------------
# NLP / Evaluation Engine
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s\u0980-\u09FF]", " ", text)
    return text.strip()


def calculate_similarity(model_answer, student_answer):
    model_answer = clean_text(model_answer)
    student_answer = clean_text(student_answer)

    if len(student_answer.split()) < 3:
        return 0.0

    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    vectors = vectorizer.fit_transform([model_answer, student_answer])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(float(similarity) * 100, 2)


def calculate_keyword_score(student_answer, keywords):
    answer = clean_text(student_answer)
    matched = []
    missing = []

    for kw in keywords:
        kw_clean = clean_text(kw)
        if kw_clean and kw_clean in answer:
            matched.append(kw)
        else:
            missing.append(kw)

    if not keywords:
        return 0.0, matched, missing

    score = (len(matched) / len(keywords)) * 100
    return round(score, 2), matched, missing


def calculate_structure_score(student_answer):
    answer = student_answer.strip()
    words = answer.split()
    score = 0

    if len(words) >= 40:
        score += 25
    elif len(words) >= 20:
        score += 15
    elif len(words) >= 10:
        score += 8

    if any(x in answer.lower() for x in ["introduction", "first", "firstly", "প্রথম", "ভূমিকা"]):
        score += 20

    if any(x in answer.lower() for x in ["example", "for example", "উদাহরণ", "যেমন"]):
        score += 20

    if any(x in answer.lower() for x in ["conclusion", "therefore", "finally", "উপসংহার", "শেষে"]):
        score += 20

    if "\n" in answer or "-" in answer or "•" in answer:
        score += 15

    return min(score, 100)


def rubric_estimation(student_answer, rubric):
    """
    Simple explainable rubric estimation.
    Each rubric item has: criteria, marks, keywords
    """
    answer = clean_text(student_answer)
    total = sum(float(item.get("marks", 0)) for item in rubric) or 1
    earned = 0
    rubric_details = []

    for item in rubric:
        criteria = item.get("criteria", "Unnamed criteria")
        marks = float(item.get("marks", 0))
        keys = item.get("keywords", [])

        if not keys:
            rubric_details.append(f"{criteria}: no keywords set, manual review needed.")
            continue

        hits = 0
        for k in keys:
            if clean_text(k) in answer:
                hits += 1

        ratio = hits / len(keys)
        item_score = marks * ratio
        earned += item_score
        rubric_details.append(f"{criteria}: {round(item_score, 2)}/{marks} based on {hits}/{len(keys)} matched indicators.")

    rubric_percentage = (earned / total) * 100
    return round(rubric_percentage, 2), rubric_details


def generate_feedback(final_score, similarity_score, keyword_score, structure_score, missing_keywords, rubric_details):
    if final_score >= 80:
        level = "Excellent answer. Your concept coverage is strong."
    elif final_score >= 65:
        level = "Good answer, but some important points are still missing."
    elif final_score >= 45:
        level = "Average answer. You understood part of the topic, but the answer needs more depth."
    else:
        level = "Weak answer. You need to improve concept coverage, structure, and key points."

    feedback = []
    feedback.append(level)
    feedback.append(f"Semantic relevance: {similarity_score}%.")
    feedback.append(f"Keyword coverage: {keyword_score}%.")
    feedback.append(f"Structure quality: {structure_score}%.")

    if missing_keywords:
        feedback.append("Missing important points: " + ", ".join(missing_keywords[:10]) + ".")

    if structure_score < 60:
        feedback.append("Improve answer structure: add introduction, organized points, example, and conclusion.")

    if rubric_details:
        feedback.append("Rubric analysis: " + " | ".join(rubric_details[:5]))

    return "\n\n".join(feedback)


def evaluate_answer(model_answer, student_answer, total_marks, keywords, rubric):
    similarity = calculate_similarity(model_answer, student_answer)
    keyword_score, matched, missing = calculate_keyword_score(student_answer, keywords)
    structure_score = calculate_structure_score(student_answer)
    rubric_score, rubric_details = rubric_estimation(student_answer, rubric)

    # Explainable weighted scoring formula
    final_percentage = (
        similarity * 0.35 +
        keyword_score * 0.25 +
        rubric_score * 0.30 +
        structure_score * 0.10
    )

    final_score = round((final_percentage / 100) * total_marks, 2)

    feedback = generate_feedback(
        final_percentage,
        similarity,
        keyword_score,
        structure_score,
        missing,
        rubric_details
    )

    return {
        "final_score": final_score,
        "final_percentage": round(final_percentage, 2),
        "similarity_score": similarity,
        "keyword_score": keyword_score,
        "structure_score": structure_score,
        "rubric_score": rubric_score,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "rubric_details": rubric_details,
        "feedback": feedback
    }


# -----------------------------
# Sample Data
# -----------------------------
def load_sample_question():
    df = get_questions()
    if len(df) > 0:
        return

    sample_rubric = [
        {
            "criteria": "Definition",
            "marks": 2,
            "keywords": ["foreign policy", "state", "external"]
        },
        {
            "criteria": "National Interest",
            "marks": 3,
            "keywords": ["national interest", "security", "sovereignty"]
        },
        {
            "criteria": "Objectives",
            "marks": 3,
            "keywords": ["economic", "diplomacy", "international cooperation"]
        },
        {
            "criteria": "Structure",
            "marks": 2,
            "keywords": ["introduction", "conclusion"]
        }
    ]

    add_question(
        "BNS 101",
        "Define foreign policy and discuss its main objectives.",
        "Foreign policy is the strategy adopted by a state to manage its external relations with other states and international organizations. Its main objectives include protecting national interest, ensuring sovereignty and security, promoting economic development, maintaining diplomatic relations, strengthening international cooperation, and improving the country's global position.",
        10,
        ["foreign policy", "state", "external relations", "national interest", "sovereignty", "security", "economic development", "diplomacy", "international cooperation"],
        sample_rubric
    )


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="ExamGuard AI",
    page_icon="🎓",
    layout="wide"
)

init_db()
load_sample_question()

st.title("🎓 ExamGuard AI")
st.caption("Rubric-Based AI Exam Answer Evaluator with Personalized Feedback")

menu = st.sidebar.radio(
    "Navigation",
    ["Evaluate Answer", "Add Question", "Teacher Dashboard", "About Project"]
)

if menu == "Evaluate Answer":
    st.header("Evaluate Student Answer")

    questions_df = get_questions()

    if len(questions_df) == 0:
        st.warning("No questions found. Please add a question first.")
    else:
        question_options = {
            f"{row['id']} | {row['course']} | {row['question'][:80]}": row["id"]
            for _, row in questions_df.iterrows()
        }

        selected_label = st.selectbox("Select Question", list(question_options.keys()))
        selected_id = question_options[selected_label]
        qrow = questions_df[questions_df["id"] == selected_id].iloc[0]

        st.subheader("Question")
        st.info(qrow["question"])

        with st.expander("Show model answer and rubric"):
            st.write("**Model Answer:**")
            st.write(qrow["model_answer"])
            st.write("**Keywords:**")
            st.write(", ".join(json.loads(qrow["keywords"])))
            st.write("**Rubric:**")
            st.json(json.loads(qrow["rubric"]))

        student_name = st.text_input("Student Name", value="Student 1")
        student_answer = st.text_area("Write Student Answer", height=220)

        if st.button("Evaluate Answer", type="primary"):
            if not student_answer.strip():
                st.error("Please write an answer first.")
            else:
                result = evaluate_answer(
                    qrow["model_answer"],
                    student_answer,
                    int(qrow["total_marks"]),
                    json.loads(qrow["keywords"]),
                    json.loads(qrow["rubric"])
                )

                save_evaluation(selected_id, student_name, student_answer, result)

                st.success("Evaluation completed.")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Final Score", f"{result['final_score']} / {qrow['total_marks']}")
                col2.metric("Similarity", f"{result['similarity_score']}%")
                col3.metric("Keyword Coverage", f"{result['keyword_score']}%")
                col4.metric("Rubric Score", f"{result['rubric_score']}%")

                st.subheader("Feedback")
                st.write(result["feedback"])

                st.subheader("Matched Keywords")
                st.write(", ".join(result["matched_keywords"]) if result["matched_keywords"] else "None")

                st.subheader("Missing Keywords")
                st.write(", ".join(result["missing_keywords"]) if result["missing_keywords"] else "None")

                st.subheader("Rubric Details")
                for line in result["rubric_details"]:
                    st.write("- " + line)

elif menu == "Add Question":
    st.header("Add New Question")

    course = st.text_input("Course Name", value="CSE / BNS / English")
    question = st.text_area("Question", height=100)
    model_answer = st.text_area("Model Answer", height=180)
    total_marks = st.number_input("Total Marks", min_value=1, max_value=100, value=10)

    keywords_text = st.text_area(
        "Important Keywords / Concepts",
        placeholder="Write comma-separated keywords: AI, machine learning, algorithm",
        height=100
    )

    st.write("Rubric Builder")
    st.caption("Add criteria with marks and keywords. Example: Definition | 2 | AI, intelligence, machine")

    rubric_rows = st.number_input("Number of rubric criteria", min_value=1, max_value=10, value=4)

    rubric = []
    for i in range(int(rubric_rows)):
        with st.expander(f"Rubric Criteria {i+1}", expanded=True):
            criteria = st.text_input(f"Criteria {i+1}", key=f"criteria_{i}")
            marks = st.number_input(f"Marks {i+1}", min_value=0.0, max_value=100.0, value=2.0, key=f"marks_{i}")
            keys = st.text_input(f"Keywords for Criteria {i+1}", key=f"keys_{i}", placeholder="comma-separated keywords")
            rubric.append({
                "criteria": criteria,
                "marks": marks,
                "keywords": [x.strip() for x in keys.split(",") if x.strip()]
            })

    if st.button("Save Question", type="primary"):
        if not question.strip() or not model_answer.strip():
            st.error("Question and model answer are required.")
        else:
            keywords = [x.strip() for x in keywords_text.split(",") if x.strip()]
            add_question(course, question, model_answer, total_marks, keywords, rubric)
            st.success("Question saved successfully.")

elif menu == "Teacher Dashboard":
    st.header("Teacher Dashboard")

    eval_df = get_evaluations()

    if len(eval_df) == 0:
        st.info("No evaluations yet.")
    else:
        st.dataframe(eval_df, use_container_width=True)

        st.subheader("Score Summary")
        st.write(eval_df[["final_score", "similarity_score", "keyword_score", "structure_score"]].describe())

        csv_data = eval_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Evaluation Report CSV",
            data=csv_data,
            file_name="examguard_ai_evaluation_report.csv",
            mime="text/csv"
        )

elif menu == "About Project":
    st.header("About ExamGuard AI")

    st.markdown("""
    **ExamGuard AI** is a rubric-based subjective exam answer evaluation system.

    It evaluates answers using four explainable components:

    1. **Semantic similarity** between model answer and student answer.
    2. **Keyword coverage** of important concepts.
    3. **Rubric-based scoring** using teacher-defined criteria.
    4. **Structure analysis** based on answer length, examples, introduction, conclusion, and formatting.

    ### Scoring Formula

    ```
    Final Score =
    35% Semantic Similarity +
    25% Keyword Coverage +
    30% Rubric Score +
    10% Structure Quality
    ```

    ### Why this project is useful

    - Helps students understand answer weaknesses.
    - Helps teachers reduce repetitive checking.
    - Gives explainable feedback instead of blind AI marking.
    - Can support Bangla, English, or mixed student answers depending on keywords and model answers.
    """)
