# dashboards/welcome_page.py
"""
Welcome / Auth page with full-page background image and fully centered layout.

Features:
- Full-page background image (embedded via base64).
- Project name, subtitle, and centered functional CTA buttons: Register / Login.
- Register form: name, email, phone, password, confirm password with validation and hints.
- Login form: email + password with hints.
- Local user storage in dashboards/users.json (auto-created).
- Passwords hashed with SHA-256 (demo only — not production secure).
- Session state tracks authenticated user.
"""

import os
import re
import json
import base64
import hashlib
import streamlit as st
from typing import Tuple

USERS_FILE = "dashboards/users.json"
BACKGROUND_IMAGE = "dashboards/assets/welcome_bg.jpg"

# ---------------- Utilities ----------------
def ensure_users_file():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump({}, f)

def load_users() -> dict:
    ensure_users_file()
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def save_users(users: dict):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

# ---------------- Validation helpers ----------------
EMAIL_RE = re.compile(r"^[\w\.-]+@[\w\.-]+\.\w+$")

def validate_registration(name: str, email: str, phone: str, password: str, confirm: str) -> Tuple[bool, str]:
    if not name.strip():
        return False, "Name is required."
    if not EMAIL_RE.match(email.strip().lower()):
        return False, "Enter a valid email address."
    if not phone.isdigit() or len(phone) < 7 or len(phone) > 15:
        return False, "Enter a valid phone number (7–15 digits)."
    if password != confirm:
        return False, "Passwords do not match."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"\d", password):
        return False, "Password must contain at least one digit."
    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter."
    if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", password):
        return False, "Password must contain at least one special character."
    users = load_users()
    if email.strip().lower() in users:
        return False, "A user with this email already exists."
    return True, "OK"

def register_user(name: str, email: str, phone: str, password: str) -> Tuple[bool, str]:
    users = load_users()
    key = email.strip().lower()
    if key in users:
        return False, "User already registered."
    users[key] = {
        "name": name.strip(),
        "email": key,
        "phone": phone.strip(),
        "password_hash": hash_password(password)
    }
    save_users(users)
    return True, "Registration successful."

def verify_login(email: str, password: str) -> Tuple[bool, str]:
    users = load_users()
    key = email.strip().lower()
    if key not in users:
        return False, "No account found with this email."
    if users[key].get("password_hash") != hash_password(password):
        return False, "Incorrect password."
    return True, "Login successful."

# ---------------- Full-page background ----------------
def set_fullpage_background(image_path=BACKGROUND_IMAGE):
    if not os.path.exists(image_path):
        return
    with open(image_path, "rb") as f:
        b = f.read()
    b64 = base64.b64encode(b).decode("utf-8")
    mime = "image/png" if image_path.lower().endswith(".png") else "image/jpeg"

    css = f"""
    <style>
    /* Full-page background */
    .stApp {{
        background-image: url("data:{mime};base64,{b64}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    /* Card-style forms */
    .stForm {{
        background-color: rgba(11, 11, 12, 0.716) !important;
        border-radius: 20px;
        padding: 20px;
        box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
    }}

    /* Buttons */
    .stButton>button {{
        border-radius: 10px;
        padding: 0.5em 1.5em;
        font-weight: bold;
        color: white;
        background-color: #1f77b4;
        border: none;
        transition: all 0.3s ease;
    }}
    .stButton>button:hover {{
        background-color: #105a8b;
        cursor: pointer;
    }}

    /* Hero Section */
    .hero-title {{
        font-size: 48px;
        font-weight: 800;
        text-align: center;
        color: white;
        margin-bottom: 8px;
        text-shadow: 2px 2px 6px rgba(0,0,0,0.7);
    }}
    .hero-sub {{
        font-size: 18px;
        text-align: center;
        color: rgba(255,255,255,0.9);
        margin-bottom: 20px;
        text-shadow: 1px 1px 4px rgba(0,0,0,0.5);
    }}
    @media (max-width: 768px){{
        .hero-title {{ font-size: 32px; }}
        .hero-sub {{ font-size: 16px; }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# ---------------- Forms ----------------
def render_registration_form():
    st.markdown("<h2 style='text-align:center; color:white;'>Create an account</h2>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        with st.form("register_form"):
            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Full Name</p>", unsafe_allow_html=True)
            name = st.text_input("Enter your full name (first & last)")

            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Email Address</p>", unsafe_allow_html=True)
            email = st.text_input("example@example.com")

            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Phone Number</p>", unsafe_allow_html=True)
            phone = st.text_input("Digits only, 7–15 characters")

            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Password</p>", unsafe_allow_html=True)
            pw = st.text_input("Min 8 chars, 1 uppercase, 1 digit, 1 special char", type="password")

            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Confirm Password</p>", unsafe_allow_html=True)
            pw2 = st.text_input("Re-enter password", type="password")

            submitted = st.form_submit_button("Register", help="Click to create your account")
            if submitted:
                ok, msg = validate_registration(name, email, phone, pw, pw2)
                if not ok:
                    st.error(msg)
                else:
                    success, rmsg = register_user(name, email, phone, pw)
                    if success:
                        st.success("Registration successful! Please login to continue.")
                        st.session_state["welcome_view"] = "login"
                        st.rerun()
                    else:
                        st.error(rmsg)


def render_login_form():
    st.markdown("<h2 style='text-align:center; color:white;'>Sign in</h2>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        with st.form("login_form"):
            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Email Address</p>", unsafe_allow_html=True)
            email = st.text_input("Enter your registered email", key="login_email")

            st.markdown("<p style='margin-bottom:2px; font-weight:bold;'>Password</p>", unsafe_allow_html=True)
            pw = st.text_input("Enter your account password", type="password", key="login_pw")

            submitted = st.form_submit_button("Login", help="Click to login")
            if submitted:
                ok, msg = verify_login(email, pw)
                if ok:
                    st.success(msg)
                    st.session_state["authenticated"] = True
                    st.session_state["current_user"] = email.strip().lower()
                    st.rerun()
                else:
                    st.error(msg)


# ---------------- Main UI ----------------
def render_welcome_page():
    st.set_page_config(page_title="Welcome — Energy Analytics", layout="wide")
    set_fullpage_background()

    # Session state
    if "welcome_view" not in st.session_state:
        st.session_state["welcome_view"] = "view"

    # Top-right buttons
    col1, col2, col3 = st.columns([8, 1, 1])
    with col2:
        if st.button("Register", key="top_register"):
            st.session_state["welcome_view"] = "register"
    with col3:
        if st.button("Login", key="top_login"):
            st.session_state["welcome_view"] = "login"

    st.markdown("<div style='height:50px'></div>", unsafe_allow_html=True)

    # Hero section
    st.markdown('<div class="hero-title"><br>🌍World Energy Consumption Detection🌍</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">🌟Powering Insight. Enabling Change.🌟<br>Understand the world’s energy story.Visualize global consumption and emissions.Predict future trends with AI-powered insights.Drive smarter, sustainable decisions.</div>', unsafe_allow_html=True)

    # Render forms based on state
    if st.session_state["welcome_view"] == "register":
        render_registration_form()
    elif st.session_state["welcome_view"] == "login":
        render_login_form()

# Entry point
if __name__ == "__main__":
    render_welcome_page()
