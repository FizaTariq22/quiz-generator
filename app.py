import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(page_title="AI Quiz Generator", page_icon="🧠", layout="centered")
st.title("🧠 AI Quiz Generator")
st.caption("Generate interactive multiple-choice quizzes in seconds using Groq")


def get_groq_client(api_key: str) -> Groq:
    key = api_key.strip() or os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("Missing Groq API key. Enter it in the sidebar or set GROQ_API_KEY in .env.")
    return Groq(api_key=key)


def extract_json_array(raw_text: str) -> list[dict]:
    cleaned = raw_text.strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()
    data = json.loads(cleaned)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list) or not data:
        raise ValueError("Model output did not contain a valid list of questions.")
    return data


def generate_quiz(
    client: Groq,
    model: str,
    topic: str,
    difficulty: str,
    num_questions: int,
    extra_notes: str = "",
) -> list[dict]:
    system_prompt = (
        "You are a quiz generator. Return ONLY valid JSON (no markdown, no extra text). "
        "Output a JSON array of objects with exact keys: "
        '"question" (string), "options" (array of 4 distinct strings), '
        '"answer" (string, must match one option exactly), and "explanation" (short string).'
    )

    user_prompt = (
        f"Create {num_questions} {difficulty} multiple-choice questions about: {topic}.\n"
        f"Additional focus or context: {extra_notes or 'General coverage'}\n"
        "Ensure each question has 4 clear options and one unambiguous correct answer."
    )

    response = client.chat.completions.create(
        model=model,
        temperature=0.5,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content or ""
    return extract_json_array(content)


# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free API key from console.groq.com",
    )
    model_choice = st.selectbox(
        "Groq Model",
        options=[
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "llama-3.1-8b-instant",
        ],
        index=0,
        help="Subject to Groq free-tier rate limits (RPM/TPM/RPD) in your console.",
    )

# Initialize session state
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "submitted" not in st.session_state:
    st.session_state.submitted = False

# Quiz setup form
with st.form("quiz_form"):
    topic = st.text_input("Quiz Topic", placeholder="e.g., Python decorators, World War II, Photosynthesis")
    col1, col2 = st.columns(2)
    with col1:
        difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1)
    with col2:
        num_questions = st.slider("Number of Questions", min_value=3, max_value=10, value=5)
    extra_notes = st.text_area(
        "Optional Study Notes / Subtopics",
        placeholder="Paste short notes or list specific subtopics to focus on...",
        height=80,
    )
    generate_clicked = st.form_submit_button("Generate Quiz", type="primary")

if generate_clicked:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        try:
            with st.spinner("Generating your quiz..."):
                client = get_groq_client(api_key_input)
                st.session_state.quiz = generate_quiz(
                    client=client,
                    model=model_choice,
                    topic=topic.strip(),
                    difficulty=difficulty,
                    num_questions=num_questions,
                    extra_notes=extra_notes.strip(),
                )
                st.session_state.submitted = False
        except Exception as exc:
            st.error(f"Could not generate quiz: {exc}")

# Render interactive quiz
quiz = st.session_state.quiz
if quiz:
    st.divider()
    st.subheader("Take the Quiz")
    user_answers: dict[int, str] = {}

    for idx, item in enumerate(quiz):
        q_text = item.get("question", f"Question {idx + 1}")
        options = item.get("options", [])
        if not isinstance(options, list) or len(options) < 2:
            continue
        user_answers[idx] = st.radio(
            f"**Q{idx + 1}.** {q_text}",
            options=options,
            index=None,
            key=f"q_{idx}",
        )

    col_sub, col_reset = st.columns([1, 1])
    with col_sub:
        if st.button("Submit Answers", type="primary"):
            st.session_state.submitted = True
    with col_reset:
        if st.button("Clear Quiz"):
            st.session_state.quiz = None
            st.session_state.submitted = False
            st.rerun()

    if st.session_state.submitted:
        score = 0
        total = len(quiz)
        st.divider()
        st.subheader("Results & Explanations")

        for idx, item in enumerate(quiz):
            correct = item.get("answer", "")
            explanation = item.get("explanation", "")
            chosen = user_answers.get(idx)
            is_correct = chosen == correct

            if is_correct:
                score += 1
                st.success(f"**Q{idx + 1}:** Correct! ({correct})")
            else:
                st.error(
                    f"**Q{idx + 1}:** Your answer: *{chosen or 'No answer'}* | "
                    f"Correct answer: **{correct}**"
                )
            if explanation:
                st.caption(explanation)

        st.info(f"**Final Score:** {score} / {total} ({round((score / max(total, 1)) * 100)}%)")