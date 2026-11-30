from pathlib import Path

import pandas as pd
import streamlit as st

from medq_logic import CODES, DISEASES, next_question, predict


st.set_page_config(page_title="MedQ", page_icon="🔎", layout="centered")

BASE = Path(__file__).resolve().parent
MAX_QUESTIONS = 20
DISCLAIMER = (
    "MedQ is an educational machine-learning demo, not a medical "
    "diagnosis or medical advice. Do not use it to decide whether "
    "to seek medical care."
)


@st.cache_data
def load_data():
    questions = pd.read_csv(BASE / "medq_questions.csv")
    diseases = pd.read_csv(BASE / "medq_diseases.csv")

    if questions["code"].duplicated().any():
        raise ValueError("Duplicate question codes found.")

    question_map = questions.set_index("code")["question"].to_dict()
    severity_map = diseases.set_index("disease")["severity"].to_dict()

    missing_questions = set(CODES) - set(question_map)
    missing_diseases = set(DISEASES) - set(severity_map)

    if missing_questions or missing_diseases:
        raise ValueError(
            f"Missing questions: {sorted(missing_questions)}; "
            f"missing diseases: {sorted(missing_diseases)}"
        )

    return question_map, severity_map


try:
    question_map, severity_map = load_data()
except Exception as error:
    st.error(f"Could not load MedQ data: {error}")
    st.stop()


if "screen" not in st.session_state:
    st.session_state.screen = "start"
if "answers" not in st.session_state:
    st.session_state.answers = {}


def restart():
    st.session_state.answers = {}
    st.session_state.screen = "start"
    st.rerun()


def show_predictions():
    answers = st.session_state.answers

    if not any(value is not None for value in answers.values()):
        st.info("Answer at least one question with Yes or No to see estimates.")
        return

    for rank, (disease, probability) in enumerate(
        predict(answers, top=3), start=1
    ):
        st.markdown(f"**{rank}. {disease}**")
        st.write(f"Model-estimated probability: {probability:.1%}")

        severity = severity_map.get(disease)

        if pd.notna(severity):
            st.caption(
                f"Dataset severity code: {int(severity)} / 5 "
                "(1 = most severe)"
            )
        else:
            st.caption("Dataset severity code: unavailable")

    st.caption(
        "These estimates apply only to the conditions in the model. "
        "They are not clinically validated personal risk estimates."
    )


logo = BASE / "medq_logo.png"
if logo.exists():
    st.image(str(logo), width=220)
else:
    st.title("MedQ")

st.caption(DISCLAIMER)
st.warning(
    "For severe or rapidly worsening symptoms, seek urgent medical "
    "help rather than continuing this demo."
)

screen = st.session_state.screen
answers = st.session_state.answers


# SCREEN 1: START
if screen == "start":
    st.header("Welcome to MedQ")
    st.write(
        "Explore how a machine-learning model narrows down possible "
        "conditions by asking up to 20 questions. You can answer "
        "Yes, No, or Skip."
    )
    st.write("Please use fictional examples for this educational demo.")

    if st.button("Start", type="primary"):
        st.session_state.screen = "questions"
        st.rerun()


# SCREEN 2: QUESTIONS
elif screen == "questions":
    if len(answers) >= MAX_QUESTIONS:
        st.session_state.screen = "results"
        st.rerun()

    code = next_question(answers)

    if code is None:
        st.session_state.screen = "results"
        st.rerun()

    st.header(f"Question {len(answers) + 1} of {MAX_QUESTIONS}")
    st.progress(len(answers) / MAX_QUESTIONS)
    st.subheader(question_map[code])

    yes, no, skip = st.columns(3)

    def record_answer(value):
        st.session_state.answers[code] = value
        st.rerun()

    if yes.button("Yes", use_container_width=True):
        record_answer(1)

    if no.button("No", use_container_width=True):
        record_answer(0)

    if skip.button("Skip", use_container_width=True):
        record_answer(None)

    st.divider()
    st.subheader("Current top three estimates")
    show_predictions()

    if st.button("View results now"):
        st.session_state.screen = "results"
        st.rerun()

    if st.button("Restart"):
        restart()


# SCREEN 3: RESULTS
elif screen == "results":
    st.header("Results")
    answered = sum(value is not None for value in answers.values())
    st.write(
        f"You viewed {len(answers)} questions and answered "
        f"{answered} with Yes or No."
    )

    show_predictions()

    st.info(
        "A condition missing from these results, or receiving a low "
        "score, does not mean it has been ruled out."
    )

    if st.button("Start again", type="primary"):
        restart()
        
    st.warning(
    "Important: MedQ cannot determine how urgent your symptoms are. "
    "A serious condition may not appear in the top three results. "
    "If you have severe chest pain, difficulty breathing, loss of "
    "consciousness, or other severe or rapidly worsening symptoms, "
    "seek emergency medical help immediately."
    )    
