import streamlit as st
import pickle
import json
import re
import pandas as pd
import requests
import os
from scipy_optimizer import EconomyMILP
from mdp_solver import EconomyMDP

EXPECTED_MODEL_VERSION = 3

# Optional SDKs for direct provider support
try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    import anthropic
except ImportError:
    anthropic = None

# --- UI CONSTANTS & STYLING ---
PAGE_TITLE = "Stochastic Valorant Shotcaller"
ACCENT_COLOR = "#00D4FF"  # Neon Cyan

def apply_custom_css():
    st.markdown(f"""
        <style>
        .main {{
            background-color: #0E1117;
            color: #FFFFFF;
        }}
        .stButton>button {{
            background-color: {ACCENT_COLOR};
            color: black;
            font-weight: bold;
            border-radius: 8px;
            border: none;
            transition: 0.3s;
        }}
        .stButton>button:hover {{
            box-shadow: 0 0 15px {ACCENT_COLOR};
            transform: scale(1.02);
        }}
        .stTextInput>div>div>input, .stTextArea>div>div>textarea {{
            background-color: #1A1C24;
            color: #FFFFFF;
            border: 1px solid #30363D;
        }}
        .stMetric {{
            background-color: #1A1C24;
            padding: 15px;
            border-radius: 10px;
            border: 1px solid #30363D;
        }}
        [data-testid="stSidebar"] {{
            background-color: #161B22;
        }}
        h1, h2, h3 {{
            color: {ACCENT_COLOR};
            font-family: 'SF Pro Display', sans-serif;
        }}
        .assignment-card {{
            padding: 10px;
            margin: 5px 0;
            background-color: #1A1C24;
            border-left: 4px solid {ACCENT_COLOR};
            border-radius: 4px;
        }}
        </style>
    """, unsafe_allow_html=True)

# --- LOAD MODEL (CACHED) ---
@st.cache_resource
def load_vct_model():
    model_path = "vct_model.pkl"
    if not os.path.exists(model_path):
        return None
    with open(model_path, "rb") as f:
        data = pickle.load(f)
    if data.get("version") != EXPECTED_MODEL_VERSION:
        st.error(
            f"Model version mismatch: pickle is v{data.get('version')}, "
            f"app expects v{EXPECTED_MODEL_VERSION}. Re-run train_and_save.py."
        )
        return None
    return data


def validate_constraints(c):
    """Coerce LLM-supplied constraints into safe ranges before passing to MILP."""
    if not isinstance(c, dict):
        return None
    try:
        risk = float(c.get("risk_tolerance_multiplier", 1.0))
        max_snipers = int(c.get("max_snipers", 1))
        min_bank = int(c.get("min_bank_next_round", 0))
        force_buy = bool(c.get("force_buy", False))
    except (TypeError, ValueError):
        return None
    return {
        "risk_tolerance_multiplier": min(1.5, max(0.8, risk)),
        "max_snipers": min(5, max(0, max_snipers)),
        "min_bank_next_round": min(45000, max(0, min_bank)),
        "force_buy": force_buy,
    }


def extract_json_object(text):
    """Pull the first JSON object out of an LLM response, tolerating fences/preamble."""
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None

# --- LLM API CALL ---
def chat_with_shotcaller(provider, api_url, api_key, model_name, context):
    system_prompt = """
    You are the Tactical Shotcaller for a pro Valorant team. Analyze context and output ONLY raw JSON:
    {
      "force_buy": bool, "max_snipers": int, 
      "risk_tolerance_multiplier": float (0.8-1.5), 
      "min_bank_next_round": int
    }
    """
    try:
        if provider == "Google Gemini":
            if not genai: return {"error": "google-generativeai not installed"}
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(model_name, system_instruction=system_prompt.strip())
            response = model.generate_content(context)
            content = response.text
        
        elif provider == "Anthropic":
            if not anthropic: return {"error": "anthropic not installed"}
            client = anthropic.Anthropic(api_key=api_key)
            message = client.messages.create(
                model=model_name,
                max_tokens=1024,
                system=system_prompt.strip(),
                messages=[{"role": "user", "content": context}]
            )
            content = message.content[0].text
            
        else: # OpenAI-Compatible (OpenRouter, Ollama, OpenAI, ngrok)
            # Robust URL handling: remove trailing slashes and /chat/completions if already present
            base_url = api_url.strip().rstrip('/')
            if base_url.endswith('/chat/completions'):
                full_url = base_url
            else:
                full_url = f"{base_url}/chat/completions"

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://huggingface.co/spaces",
                "X-Title": "Stochastic Valorant Shotcaller"
            }
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt.strip()},
                    {"role": "user", "content": context}
                ],
                "temperature": 0.1
            }
            
            try:
                res = requests.post(full_url, json=payload, headers=headers, timeout=60)
            except Exception as conn_err:
                st.error(f"Network Connection Failed: {conn_err}")
                return None
            
            if res.status_code != 200:
                st.error(f"API Error ({res.status_code})")
                with st.expander("Show Technical Details"):
                    st.write(f"URL: `{full_url}`")
                    st.code(res.text)
                return None
                
            try:
                content = res.json()["choices"][0]["message"]["content"].strip()
            except Exception as json_err:
                st.error(f"Failed to parse JSON response: {json_err}")
                with st.expander("Show Raw Response"):
                    st.code(res.text)
                return None

        return extract_json_object(content)
    except Exception as e:
        st.error(f"LLM Connection Failed ({provider}): {e}")
        return None

# --- MAIN APP ---
st.set_page_config(page_title=PAGE_TITLE, layout="wide", initial_sidebar_state="expanded")
apply_custom_css()

# Initialize MDP (one-time)
@st.cache_resource
def get_mdp():
    mdp = EconomyMDP()
    mdp.solve()
    return mdp

# Header
st.title("🛡️ Stochastic Valorant Shotcaller")
st.caption("v2.1 | Data-Driven Economy Optimization | Scipy HiGHS Solver")

# Sidebar - Settings & Config
with st.sidebar:
    st.header("⚙️ System Config")
    with st.expander("LLM Shotcaller Settings"):
        provider = st.selectbox("Provider", ["OpenRouter", "OpenAI", "Anthropic", "Google Gemini", "Local (Ollama/ngrok)"])
        
        # Presets
        default_url = "https://openrouter.ai/api/v1"
        default_model = "deepseek/deepseek-r1"
        
        if provider == "OpenAI":
            default_url = "https://api.openai.com/v1"
            default_model = "gpt-4o"
        elif provider == "Anthropic":
            default_url = "N/A"
            default_model = "claude-3-5-sonnet-20240620"
        elif provider == "Google Gemini":
            default_url = "N/A"
            default_model = "gemini-1.5-pro"
        elif provider == "Local (Ollama/ngrok)":
            default_url = "http://localhost:11434/v1"
            default_model = "deepseek-r1:8b"
            
        api_url = st.text_input("API Base URL", value=default_url, disabled=(provider in ["Anthropic", "Google Gemini"]))
        api_key = st.text_input("API Key", value="", type="password", help="Stored only in your browser's session state.")
        model_name = st.text_input("Model Name", value=default_model)
        
        st.info("🔒 **Privacy**: Your API key is used only for requests and is never stored on the server.")
        
    st.divider()
    st.header("📍 Match State")
    current_round = st.slider("Round Number", 1, 12, 11)
    current_bank = st.number_input("Team Credits (Bank)", value=14000, step=100)
    current_map = st.selectbox("Map", ["Abyss", "Ascent", "Bind", "Breeze", "Corrode", "Fracture", "Haven", "Icebox", "Lotus", "Pearl", "Split", "Sunset"])
    current_side = st.radio("Side", ["Defender", "Attacker"], horizontal=True)
    team_rating = st.slider("Team Skill Rating", 0.5, 1.5, 1.1)

# Main Panel
col1, col2 = st.columns([1, 1.5], gap="large")

with col1:
    st.subheader("📝 Tactical Context")
    situation = st.text_area(
        "Describe the current situation:", 
        placeholder="e.g., We are down 4-6, they have dual OPs, we have 2 ultimates available...",
        height=150
    )
    
    if st.button("Generate Strategy"):
        if not situation:
            st.warning("Please enter some tactical context.")
        else:
            with st.spinner(f"Engaging {model_name} Shotcaller..."):
                raw = chat_with_shotcaller(provider, api_url, api_key, model_name, situation)

            constraints = validate_constraints(raw)
            if constraints:
                st.session_state.constraints = constraints
                st.success("Shotcaller Analysis Complete")
                st.json(constraints)
            elif raw is not None:
                st.error("Shotcaller returned malformed constraints. Try again.")
                st.json(raw)

with col2:
    st.subheader("🎯 Optimal Assignments")
    
    if "constraints" in st.session_state:
        model_data = load_vct_model()
        if model_data:
            mdp = get_mdp()
            
            # Use the encoding persisted at training time so map codes line up
            # with whatever XGBoost actually saw. Fall back to -1 for unknowns.
            map_categories = model_data.get("map_categories") or {}
            map_idx = map_categories.get(current_map, -1)
            side_idx = 1 if current_side == "Defender" else 0
            
            # Simplified match_state mapping for W_j extraction
            # Replicating logic from pipeline.py but for the dashboard
            weights = {}
            tiers = model_data["loadout_tiers"]
            xgb = model_data["model"]
            
            for tier, bounds in tiers.items():
                input_df = pd.DataFrame([{
                    'map_encoded': map_idx,
                    'side_encoded': side_idx,
                    'team_loadout_value': bounds["avg"] * 5,
                    'enemy_loadout_value': 22500, # Base benchmark
                    'team_mean_rating': team_rating,
                }])
                weights[tier] = xgb.predict_proba(input_df)[0][1]
            
            # Solve the MILP
            lambda_t = max(0, 1 - (current_round / 12.0))
            solver = EconomyMILP(mdp, weights, st.session_state.constraints, current_bank, current_round, lambda_t)
            
            # Loadout Descriptions
            LOADOUT_DESC = {
                "Eco": "Classic / No Armor. Pure saving for next round.",
                "Anti-Eco": "Sheriff/SMG + Light Armor. High risk, high reward save.",
                "Brawl": "Guardian/Specter + Full Armor. Competitive in close range.",
                "Full": "Vandal/Phantom + Full Armor. Standard professional buy.",
                "Elite": "Operator / Heavy Utility + Full Armor. Maximum team impact."
            }
            
            try:
                result = solver.solve()
                
                # Render Metrics
                m_col1, m_col2 = st.columns(2)
                m_col1.metric("Objective Value", f"{result['objective_value']:.4f}")
                m_col2.metric("Team Spend", f"${result['team_spend']}")
                
                st.divider()
                
                for player, loadout in result['assignments'].items():
                    desc = LOADOUT_DESC.get(loadout, "")
                    st.markdown(f"""
                    <div class="assignment-card">
                        <b>{player}</b>: <span style="color:{ACCENT_COLOR}">{loadout}</span><br>
                        <small style="color: #888;">{desc}</small>
                    </div>
                    """, unsafe_allow_html=True)
                    
                st.info(f"Remaining Bank: ${result['remaining_bank']}")
                
            except Exception as e:
                st.error(f"Optimization Failure: {e}")
        else:
            st.error("Model Error: `vct_model.pkl` not found. Please run `train_and_save.py`.")
    else:
        st.info("Awaiting strategy generation...")

# Footer
st.divider()
st.markdown(f"""
<div style="text-align: center; color: #666;">
    Built for Stochastic Team Economy Optimization | Powered by Scipy & XGBoost
</div>
""", unsafe_allow_html=True)
