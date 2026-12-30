
from pathlib import Path

import joblib
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

SMS_MODEL_PATH = BASE_DIR / "models" / "spam_classifier.joblib"
EMAIL_MODEL_PATH = BASE_DIR / "models" / "email_spam_classifier.joblib"

st.set_page_config(
    page_title="SpamShield | Spam Classifier",
    page_icon="🛡️",
    layout="wide",
)


# -------------------- Model Loading --------------------

@st.cache_resource
def load_sms_model():
    saved = joblib.load(SMS_MODEL_PATH)
    return saved["vectorizer"], saved["classifier"]


@st.cache_resource
def load_email_model():
    saved = joblib.load(EMAIL_MODEL_PATH)
    return saved["vectorizer"], saved["model"]


# -------------------- Custom Styling --------------------

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(
            135deg, #080F1D 0%, #101C30 55%, #14243A 100%
        );
        color: #F1F5F9;
    }

    .block-container {
        padding-top: 1rem;
        padding-bottom: 1rem;
        max-width: 1400px;
    }

    .main-title {
        text-align: center;
        font-size: 46px;
        font-weight: 800;
        letter-spacing: -1px;
        color: #F8FAFC;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #94A3B8;
        font-size: 16px;
        margin-bottom: 10px;
    }

    h1, h2, h3 {
        color: #E2E8F0 !important;
        font-weight: 700 !important;
    }

    p, label, .stMarkdown {
        color: #CBD5E1;
    }

    /* -------------------- Email Subject Input -------------------- */

    /* Email subject input */
div[data-testid="stTextInput"] input {
    background-color: #111D30 !important;
    color: #F8FAFC !important;
    -webkit-text-fill-color: #F8FAFC !important;
    border: 1px solid #33465F !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    color-scheme: dark !important;
}

/* Prevent Chrome autofill from applying a light background */
div[data-testid="stTextInput"] input:-webkit-autofill,
div[data-testid="stTextInput"] input:-webkit-autofill:hover,
div[data-testid="stTextInput"] input:-webkit-autofill:focus {
    -webkit-box-shadow: 0 0 0 1000px #111D30 inset !important;
    -webkit-text-fill-color: #F8FAFC !important;
    caret-color: #F8FAFC !important;
}

/* Subject input focus */
div[data-testid="stTextInput"] input:focus {
    border: 1px solid #38BDF8 !important;
    outline: none !important;
}

    /* -------------------- Email Body and SMS Textarea -------------------- */

    textarea,
    [data-baseweb="textarea"] textarea {
        background: #111D30 !important;
        background-color: #111D30 !important;
        color: #F8FAFC !important;
        -webkit-text-fill-color: #F8FAFC !important;
        border: 1px solid #33465F !important;
        border-radius: 12px !important;
        font-size: 15px !important;
        padding: 15px !important;
        box-shadow: none !important;
    }

    textarea:focus,
    [data-baseweb="textarea"]:focus-within textarea {
        border: 1px solid #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.15) !important;
    }

    textarea::placeholder {
        color: #71839C !important;
        -webkit-text-fill-color: #71839C !important;
        opacity: 1 !important;
    }

    /* -------------------- Buttons -------------------- */

    button[kind="primary"] {
        background: linear-gradient(90deg, #0284C7, #2563EB) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 10px !important;
        transition: all 0.2s ease;
    }

    button[kind="primary"]:hover {
        background: linear-gradient(90deg, #0EA5E9, #3B82F6) !important;
        box-shadow: 0 4px 18px rgba(14, 165, 233, 0.25);
        transform: translateY(-1px);
    }

    button[kind="secondary"] {
        background-color: #17263B !important;
        color: #CBD5E1 !important;
        border: 1px solid #33465F !important;
        border-radius: 9px !important;
        transition: all 0.2s ease;
    }

    button[kind="secondary"]:hover {
        background-color: #243A55 !important;
        border-color: #38BDF8 !important;
        color: #F8FAFC !important;
    }

    /* -------------------- Result Card -------------------- */

    .result-card {
        padding: 30px 20px;
        border-radius: 16px;
        background: linear-gradient(145deg, #17263B, #1B2D45);
        border: 1px solid #344963;
        text-align: center;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
        margin-top: 10px;
        margin-bottom: 20px;
    }

    .result-label {
        font-size: 28px;
        font-weight: 800;
        letter-spacing: 0.5px;
    }

    .result-description {
        color: #CBD5E1;
        font-size: 15px;
        margin-top: 12px;
        margin-bottom: 0;
    }

    /* -------------------- Progress Bars -------------------- */

    [data-testid="stProgressBar"] > div {
        background-color: #26364D !important;
        border-radius: 20px;
    }

    [data-testid="stProgressBar"] > div > div {
        border-radius: 20px;
    }

    /* -------------------- Warning Messages -------------------- */

    [data-testid="stAlert"] {
        background: #17263B !important;
        background-color: #17263B !important;
        border: 1px solid #344963 !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
    }

    [data-testid="stAlert"] > div {
        background: #17263B !important;
        background-color: #17263B !important;
        color: #E2E8F0 !important;
        border-radius: 12px !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span {
        color: #E2E8F0 !important;
    }

    [data-testid="stAlert"] svg {
        fill: #E2E8F0 !important;
    }

    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
        color: #E2E8F0 !important;
    }

    /* -------------------- Other Styling -------------------- */

    .stCaption {
        color: #94A3B8 !important;
    }

    hr {
        border-color: #293B52 !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"] {
        background: transparent !important;
    }

</style>
""", unsafe_allow_html=True)


# -------------------- Session State --------------------

defaults = {
    "email_subject": "",
    "email_body": "",
    "sms_message": "",
    "result": None,
    "result_mode": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_current_input():
    mode = st.session_state.get("classification_mode", "Email")

    st.session_state.pop("validation_error", None)

    if mode == "Email":
        st.session_state["email_subject"] = ""
        st.session_state["email_body"] = ""
    else:
        st.session_state["sms_message"] = ""

    st.session_state["result"] = None
    st.session_state["result_mode"] = None


def set_email_example(subject, body):
    st.session_state.pop("validation_error", None)

    st.session_state["email_subject"] = subject
    st.session_state["email_body"] = body
    st.session_state["result"] = None
    st.session_state["result_mode"] = None


def set_sms_example(message):
    st.session_state.pop("validation_error", None)

    st.session_state["sms_message"] = message
    st.session_state["result"] = None
    st.session_state["result_mode"] = None


# -------------------- Header --------------------

st.markdown(
    '<div class="main-title">🛡️ SpamShield</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Email and SMS Spam Detection powered by Machine Learning'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# -------------------- Classification Mode --------------------

st.subheader("Choose Classification Type")

mode = st.radio(
    "Classification type",
    ["Email", "SMS"],
    horizontal=True,
    label_visibility="collapsed",
    key="classification_mode",
)


# Load correct model
if mode == "Email":
    vectorizer, classifier = load_email_model()
else:
    vectorizer, classifier = load_sms_model()


# -------------------- Examples --------------------

email_examples = [
    (
        "Congratulations! You have won a prize",
        "Dear customer, claim your free reward immediately "
        "by clicking this link."
    ),
    (
        "Project meeting tomorrow",
        "Hi team, please find the updated project report attached. "
        "Let me know if you have any questions."
    ),
    (
        "Exclusive offer just for you",
        "You have been selected for a special reward. "
        "Act now to claim your free gift."
    ),
]

sms_examples = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we meeting for lunch today?",
    "URGENT! Claim your free reward by clicking this link.",
]


left, right = st.columns([1.2, 1], gap="large")


# -------------------- Input Section --------------------

with left:

    st.subheader("📩 Enter Your " + mode)

    if mode == "Email":

        email_subject = st.text_input(
            "Email Subject",
            placeholder="Enter the email subject...",
            key="email_subject",
        )

        email_body = st.text_area(
            "Email Body",
            placeholder="Enter the email message body here...",
            height=190,
            key="email_body",
        )

        st.caption(
            "Enter the subject and optionally the email body. "
            "A subject is required for email classification."
        )

        message = (
            f"Subject: {email_subject.strip()}\n\n"
            f"{email_body.strip()}"
        )

    else:

        message = st.text_area(
            "SMS Message",
            placeholder="Example: Congratulations! You have won a free prize...",
            height=220,
            label_visibility="collapsed",
            key="sms_message",
        )

        st.caption(
            "Enter an SMS message to check whether it is spam or legitimate."
        )

    analyze_col, clear_col = st.columns([3, 1])

    with analyze_col:
        classify = st.button(
            "🔍 Analyze " + mode,
            type="primary",
            use_container_width=True,
        )

    with clear_col:
        st.button(
            "🧹 Clear",
            type="secondary",
            use_container_width=True,
            on_click=clear_current_input,
        )

    st.markdown("**Try an example:**")

    if mode == "Email":

        for index, (subject, body) in enumerate(email_examples):

            example_label = f"Example {index + 1}: {subject}"

            st.button(
                example_label,
                key=f"email_example_{index}",
                use_container_width=True,
                on_click=set_email_example,
                args=(subject, body),
            )

    else:

        for index, example in enumerate(sms_examples):

            st.button(
                example,
                key=f"sms_example_{index}",
                use_container_width=True,
                on_click=set_sms_example,
                args=(example,),
            )


# -------------------- Classification --------------------

if classify:

    if mode == "Email" and not email_subject.strip():

        st.session_state["result"] = None
        st.session_state["result_mode"] = None

        st.session_state["validation_error"] = (
            "Please enter an email subject before analyzing. "
            "Ordinary SMS messages should be analyzed in SMS mode."
        )

    elif mode == "SMS" and not message.strip():

        st.session_state["result"] = None
        st.session_state["result_mode"] = None

        st.session_state["validation_error"] = (
            "Please enter an SMS message first."
        )

    else:

        st.session_state.pop("validation_error", None)

        try:

            features = vectorizer.transform([message])

            prediction = int(classifier.predict(features)[0])
            probabilities = classifier.predict_proba(features)[0]

            st.session_state["result"] = {
                "prediction": prediction,
                "ham_probability": float(probabilities[0]),
                "spam_probability": float(probabilities[1]),
            }

            st.session_state["result_mode"] = mode

        except Exception:

            st.session_state["result"] = None
            st.session_state["result_mode"] = None

            st.session_state["validation_error"] = (
                "Something went wrong while analyzing this content. "
                "Please check your input and try again."
            )


# -------------------- Results Section --------------------

with right:

    st.subheader("📊 Detection Results")

    if st.session_state.get("validation_error"):

        st.warning(st.session_state["validation_error"])

    result = st.session_state.get("result")

    if result and st.session_state.get("result_mode") == mode:

        prediction = result["prediction"]
        ham_probability = result["ham_probability"]
        spam_probability = result["spam_probability"]

        if prediction == 1:

            st.markdown("""
            <div class="result-card">
                <div class="result-label" style="color:#ff6464;">
                    🚨 SPAM DETECTED
                </div>
                <p class="result-description">
                    This content appears to be unwanted or suspicious.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div class="result-label" style="color:#4ade80;">
                    ✅ LEGITIMATE CONTENT
                </div>
                <p class="result-description">
                    This content appears to be legitimate.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Prediction Probabilities")

        st.write(f"Ham: {ham_probability * 100:.2f}%")
        st.progress(ham_probability)

        st.write(f"Spam: {spam_probability * 100:.2f}%")
        st.progress(spam_probability)

        st.caption(
            "Probabilities are model estimates, not guarantees. "
            "Always review suspicious content carefully."
        )

    elif not st.session_state.get("validation_error"):

        st.markdown("""
        <div class="result-card">
            <div style="font-size:42px;">🛡️</div>
            <h3 style="color:#F1F5F9;">Awaiting Analysis</h3>
            <p class="result-description">
                Enter your content and click Analyze to see the
                spam detection result.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        **How it works**

        1. Select Email or SMS classification.
        2. Enter the content to analyze.
        3. TF-IDF converts text into numerical features.
        4. Naive Bayes predicts whether it is spam or legitimate.
        5. View the prediction probabilities.
        """)


# -------------------- Footer --------------------

st.divider()

st.markdown(
    "<center style='color:#91a2b8;'>"
    "SpamShield | Built with Python, NumPy and Streamlit"
    "</center>",
    unsafe_allow_html=True,
)
