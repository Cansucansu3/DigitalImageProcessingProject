import base64
import streamlit as st
import cv2
import numpy as np
import time
from math import ceil
import json
import hashlib
import re
from pathlib import Path
from region_processing.region_processor import DEFAULT_PARAMS
from streamlit.components.v1 import declare_component
from integration.gameplay import decode_png, detect_game_pair, save_independent_pair
from integration.game_interaction import feedback_markers, score_click
from integration.game_targets import gameplay_target_ids
from integration.hint_system import (HINT_POLICIES, HintState, extract_hint_features,
                                     hint_message, next_hint, request_hint)

st.set_page_config(
    page_title="Visual Detective Battle - CS4007",
    page_icon="🕵️",
    layout="wide"
)

# --- CUSTOM STYLING (CLEAN ARCADE GAME THEME) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inria+Serif:wght@400;700&display=swap');
    /* Widen the main game arena so large images fit comfortably side by side */
    .block-container {
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }

    /* Arena Top Banner */
    .hero-banner {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 50%, #ec4899 100%);
        padding: 1.1rem;
        border-radius: 18px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px rgba(147, 51, 234, 0.25);
        margin-bottom: 1rem;
    }

    /* Turn the Main Start Button into the Giant Colorful Hero Card (2 clean lines, no truncation) */
    .st-key-hero_start_btn button {
        background: linear-gradient(135deg, #4f46e5 0%, #9333ea 50%, #ec4899 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 22px !important;
        padding: 2.2rem 1.5rem !important;
        height: auto !important;
        min-height: 150px !important;
        box-shadow: 0 14px 35px rgba(147, 51, 234, 0.4) !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        width: 100% !important;
    }
    .st-key-hero_start_btn button:hover {
        transform: scale(1.025) !important;
        box-shadow: 0 18px 42px rgba(236, 72, 153, 0.6) !important;
    }
    .st-key-hero_start_btn button div,
    .st-key-hero_start_btn button p {
        white-space: pre-line !important;
        overflow: visible !important;
        text-overflow: clip !important;
        text-align: center !important;
        font-size: 2rem !important;
        font-weight: 900 !important;
        letter-spacing: 0.5px !important;
        line-height: 1.45 !important;
        color: #ffffff !important;
        margin: 0 auto !important;
        width: 100% !important;
    }

    /* Dead-Center the Difficulty Pills */
    div[data-testid="stRadio"] {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    div[data-testid="stRadio"] > div {
        display: flex !important;
        justify-content: center !important;
        width: 100% !important;
    }
    div[role="radiogroup"] {
        display: flex !important;
        justify-content: center !important;
        align-items: center !important;
        width: fit-content !important;
        margin: 0 auto !important;
        gap: 1rem !important;
    }
    div[role="radiogroup"] label {
        background: #1e293b !important;
        border: 2px solid #475569 !important;
        padding: 12px 22px !important;
        border-radius: 14px !important;
        font-weight: 700 !important;
        transition: all 0.2s !important;
        margin: 0 !important;
    }
    div[role="radiogroup"] label:hover {
        border-color: #a855f7 !important;
    }

    /* Metric Boxes */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border: 1px solid #8b5cf6;
        padding: 12px 16px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.15);
    }
    div[data-testid="stMetricLabel"] {
        color: #c4b5fd !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
    }

    /* Sharp 90-degree corners on images */
    div[data-testid="stImage"] img {
        border-radius: 0px !important;
    }
</style>
""", unsafe_allow_html=True)

# --- DIFFICULTY CONFIGURATION ---
game_canvas = declare_component(
    "recognition_pair", path=str(Path(__file__).resolve().parent / "integration" / "game_canvas")
)


@st.cache_data(max_entries=16, show_spinner=False)
def canvas_png(image):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")


DIFFICULTY_SETTINGS = {
    "Easy": {
        "time_limit": 90,
        "hit_points": 100,
        "miss_penalty": 15,
        "hint_mode": "easy",
        "badge": "🟢 ROOKIE",
    },
    "Medium": {
        "time_limit": 60,
        "hit_points": 150,
        "miss_penalty": 25,
        "hint_mode": "medium",
        "badge": "🟡 INVESTIGATOR",
    },
    "Hard": {
        "time_limit": 45,
        "hit_points": 200,
        "miss_penalty": 40,
        "hint_mode": "hard",
        "badge": "🔴 FORENSIC MASTER",
    },
}


def difficulty_rules(settings):
    policy = HINT_POLICIES[settings["hint_mode"]]
    hint_costs = " / ".join(str(cost) for cost in policy.costs)
    if len(policy.costs) == 2:
        hint_costs += " / disabled"
    return (
        f"{settings['time_limit']}s · +{settings['hit_points']} correct · "
        f"−{settings['miss_penalty']} incorrect · Hint stages (pts) {hint_costs} · "
        f"{policy.allowance} requests"
    )


HOME_PAGE_STYLE = """
<style>
    [data-testid="stHeader"], [data-testid="stSidebar"],
    [data-testid="stToolbar"], [data-testid="stFooter"] {
        display: none !important;
    }
    html, body, #root, .stApp, [data-testid="stAppViewContainer"] {
        height: 100% !important;
        min-height: 100% !important;
        overflow: hidden !important;
        background: #07112f !important;
    }
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"],
    .block-container {
        width: 100% !important;
        max-width: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }
    .st-key-home_scene {
        position: fixed !important;
        inset: 0 !important;
        width: 100vw !important;
        height: 100vh !important;
        height: 100dvh !important;
        min-height: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
        z-index: 1 !important;
        background: #07112f url('/app/static/winter-home-bg.png') center center / 100% 100% no-repeat !important;
    }
    .st-key-home_scene [data-testid="stVerticalBlock"] {
        position: relative !important;
        height: 100% !important;
        min-height: 0 !important;
    }
    .st-key-home_scene .st-key-home_title {
        position: absolute !important;
        left: 10.7% !important;
        top: 8.2% !important;
        width: max-content !important;
        max-width: 70vw !important;
        z-index: 4 !important;
        transform: none !important;
    }
    .st-key-home_scene .st-key-home_title [data-testid="stVerticalBlock"] {
        height: auto !important;
    }
    .st-key-home_scene .home-title {
        margin: 0 !important;
        color: #f4ff49 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
        font-size: clamp(27px, 3.05vw, 60px) !important;
        font-weight: 400 !important;
        line-height: 1.18 !important;
        letter-spacing: .015em !important;
        text-shadow: 0 0 5px rgba(246, 255, 75, .95),
                     0 0 15px rgba(230, 255, 51, .8),
                     0 0 26px rgba(209, 255, 0, .45) !important;
    }
    .st-key-home_scene .home-title-line {
        display: block !important;
        white-space: nowrap !important;
    }
    .st-key-home_scene .home-title-the {
        font-size: .78em !important;
    }
    .st-key-home_scene .st-key-home_easy,
    .st-key-home_scene .st-key-home_mid,
    .st-key-home_scene .st-key-home_hard,
    .st-key-home_scene .st-key-home_start {
        position: absolute !important;
        z-index: 5 !important;
        transform: translate(-50%, -50%) !important;
    }
    .st-key-home_scene .st-key-home_easy,
    .st-key-home_scene .st-key-home_mid,
    .st-key-home_scene .st-key-home_hard {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        width: clamp(88px, 7vw, 130px) !important;
        min-width: clamp(88px, 7vw, 130px) !important;
        max-width: none !important;
        height: clamp(76px, 6.4vw, 130px) !important;
        min-height: clamp(76px, 6.4vw, 130px) !important;
        flex: 0 0 auto !important;
        overflow: visible !important;
    }
    .st-key-home_scene .st-key-home_easy { left: 32.1% !important; top: 55.2% !important; }
    .st-key-home_scene .st-key-home_mid { left: 18.4% !important; top: 79.8% !important; }
    .st-key-home_scene .st-key-home_hard { left: 27.2% !important; top: 89.7% !important; }
    .st-key-home_scene .st-key-home_easy button,
    .st-key-home_scene .st-key-home_mid button,
    .st-key-home_scene .st-key-home_hard button {
        width: clamp(88px, 7vw, 130px) !important;
        height: clamp(76px, 6.4vw, 130px) !important;
        min-width: clamp(88px, 7vw, 130px) !important;
        min-height: clamp(76px, 6.4vw, 130px) !important;
        max-width: none !important;
        aspect-ratio: 1 / 1 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        flex: 0 0 auto !important;
        box-sizing: border-box !important;
        padding: 0 !important;
        margin: 0 !important;
        border-radius: 50% !important;
        border: 1px solid transparent !important;
        background: rgba(6, 25, 54, .68) !important;
        color: #fff !important;
        font-family: 'Inria Serif', Georgia, serif !important;
        font-size: clamp(13px, 1.15vw, 19px) !important;
        letter-spacing: .02em !important;
        text-shadow: 0 1px 4px rgba(0, 0, 0, .85) !important;
        box-shadow: none !important;
        transition: transform .22s ease, font-size .22s ease,
                    border-color .22s ease, box-shadow .22s ease,
                    background .22s ease !important;
    }
    .st-key-home_scene .st-key-home_easy button *,
    .st-key-home_scene .st-key-home_mid button *,
    .st-key-home_scene .st-key-home_hard button * {
        font-family: 'Inria Serif', Georgia, serif !important;
        font-size: inherit !important;
        font-weight: 400 !important;
    }
    .st-key-home_scene .st-key-home_easy button:hover,
    .st-key-home_scene .st-key-home_mid button:hover,
    .st-key-home_scene .st-key-home_hard button:hover {
        transform: scale(1.12) !important;
        font-size: clamp(16px, 1.45vw, 23px) !important;
        border-color: rgba(255, 255, 255, .98) !important;
        background: rgba(6, 25, 54, .18) !important;
        box-shadow: 0 0 14px 4px rgba(255, 255, 255, .98),
                    0 0 42px 16px rgba(137, 227, 255, .78) !important;
    }
    .st-key-home_scene .st-key-home_easy button:focus-visible,
    .st-key-home_scene .st-key-home_mid button:focus-visible,
    .st-key-home_scene .st-key-home_hard button:focus-visible {
        outline: 2px solid #f5f7ff !important;
        outline-offset: 3px !important;
    }
    .st-key-home_scene .st-key-home_easy button[data-testid="stBaseButton-primary"],
    .st-key-home_scene .st-key-home_mid button[data-testid="stBaseButton-primary"],
    .st-key-home_scene .st-key-home_hard button[data-testid="stBaseButton-primary"] {
        border-color: rgba(255, 255, 255, .98) !important;
        background: rgba(6, 25, 54, .18) !important;
        box-shadow: 0 0 14px 4px rgba(255, 255, 255, .98),
                    0 0 42px 16px rgba(137, 227, 255, .78) !important;
    }
    .st-key-home_scene .st-key-home_easy button[data-testid="stBaseButton-primary"] *,
    .st-key-home_scene .st-key-home_mid button[data-testid="stBaseButton-primary"] *,
    .st-key-home_scene .st-key-home_hard button[data-testid="stBaseButton-primary"] * {
        color: #fff !important;
        -webkit-text-fill-color: #fff !important;
        text-shadow: 0 1px 5px rgba(0, 0, 0, .95) !important;
    }
    .st-key-home_scene .st-key-home_start {
        left: 86.8% !important;
        top: 67.3% !important;
        width: max-content !important;
        height: auto !important;
    }
    .st-key-home_scene .st-key-home_start button {
        width: max-content !important;
        min-width: 0 !important;
        max-width: none !important;
        height: auto !important;
        min-height: 0 !important;
        display: inline-flex !important;
        border: 0 !important;
        border-bottom: 2px solid rgba(255, 255, 226, .95) !important;
        border-radius: 0 !important;
        padding: 0 2px 5px 0 !important;
        background: transparent !important;
        color: #fffde7 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
        font-size: clamp(27px, 2.7vw, 48px) !important;
        font-weight: 400 !important;
        text-align: left !important;
        text-shadow: 0 0 7px #fff, 0 0 20px #fff6a6, 0 0 38px #ffdb55 !important;
        box-shadow: 0 9px 16px -13px #fff4a0 !important;
        transition: transform .2s ease, text-shadow .2s ease, box-shadow .2s ease !important;
    }
    .st-key-home_scene .st-key-home_start button div,
    .st-key-home_scene .st-key-home_start button p,
    .st-key-home_scene .st-key-home_start button span {
        margin: 0 !important;
        color: #fffde7 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
        font-size: clamp(30px, 2.7vw, 48px) !important;
        font-weight: 400 !important;
        line-height: 1 !important;
        text-shadow: 0 0 7px #fff, 0 0 20px #fff6a6, 0 0 38px #ffdb55 !important;
    }
    .st-key-home_scene .st-key-home_start button:hover {
        transform: translateY(-3px) scale(1.06) !important;
        text-shadow: 0 0 9px #fff, 0 0 26px #fff6a6, 0 0 48px #ffdb55 !important;
        box-shadow: 0 10px 26px -8px #fff4a0 !important;
    }
    .home-rules {
        position: absolute;
        z-index: 4;
        top: 73%;
        right: 3%;
        width: min(24rem, 35vw);
        margin: 0;
        padding: .45rem .7rem;
        border-radius: .65rem;
        background: #07112fe6;
        color: #f5f7ff;
        font-size: .9rem;
        line-height: 1.4;
        text-align: center;
    }
    @media (max-width: 820px), (max-height: 540px) {
        .home-rules { top: 74%; right: 5%; width: 90%; }
        .st-key-home_scene .st-key-home_start { left: 50% !important; top: 87% !important; }
        .st-key-home_scene .st-key-home_easy { left: calc(50% - 100px) !important; }
        .st-key-home_scene .st-key-home_mid { left: 50% !important; }
        .st-key-home_scene .st-key-home_hard { left: calc(50% + 100px) !important; }
        .st-key-home_scene .st-key-home_easy,
        .st-key-home_scene .st-key-home_mid,
        .st-key-home_scene .st-key-home_hard { top: 66% !important; }
        .st-key-home_scene .st-key-home_easy,
        .st-key-home_scene .st-key-home_mid,
        .st-key-home_scene .st-key-home_hard {
            width: 88px !important;
            min-width: 88px !important;
            height: 76px !important;
            min-height: 76px !important;
        }
    }
</style>
"""

GAME_PAGE_STYLE = """
<style>
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stFooter"] {
        display: none !important;
    }
    html, body, #root, .stApp, [data-testid="stAppViewContainer"] {
        min-height: 100% !important;
        background: #140306 url('/app/static/game-page-bg.png') center center / 100% 100% fixed no-repeat !important;
    }
    [data-testid="stSidebar"]:not([data-collapsed="true"]) {
        width: clamp(380px, 29vw, 600px) !important;
        min-width: clamp(380px, 29vw, 600px) !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(rgba(28, 2, 5, .18), rgba(28, 2, 5, .18)),
                    url('/app/static/game-page-bg.png') left top / 100vw 100vh no-repeat !important;
        backdrop-filter: blur(2px);
        border-right: 1px solid rgba(255, 226, 204, .08) !important;
    }
    [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
        background: transparent !important;
    }
    .block-container {
        max-width: none !important;
        padding: 11.4vh 2.5vw 3vh 1.5vw !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: .55rem !important;
    }
    .game-sidebar-title {
        margin: 0 0 1.2rem .8rem;
        padding-top: 3vh;
        color: #f3ff42;
        font: 400 clamp(24px, 2vw, 38px)/1.1 'Inria Serif', Georgia, serif;
        letter-spacing: .02em;
        text-shadow: 0 0 7px rgba(240, 255, 65, .9), 0 0 18px rgba(228, 255, 0, .5);
    }
    .game-section-label {
        color: #fff7ef;
        font: 400 1.15rem 'Inria Serif', Georgia, serif;
        margin: .1rem 0 .55rem;
    }
    .difficulty-label {
        margin: .12rem 0 .4rem;
        color: #fffaf5;
        text-align: center;
        font: 400 clamp(13px, .9vw, 17px) 'Inria Serif', Georgia, serif;
        text-shadow: 0 1px 5px rgba(0, 0, 0, .6);
        transition: color .18s ease, text-shadow .18s ease, transform .18s ease;
        transform-origin: center top;
    }
    .difficulty-label:hover,
    .difficulty-label.is-selected,
    .st-key-game_difficulty_card:has(.st-key-game_rank_0 button:hover) .difficulty-label-0,
    .st-key-game_difficulty_card:has(.st-key-game_rank_1 button:hover) .difficulty-label-1,
    .st-key-game_difficulty_card:has(.st-key-game_rank_2 button:hover) .difficulty-label-2 {
        color: #fff8a6 !important;
        text-shadow: 0 0 5px #fff7a1, 0 0 13px rgba(255, 238, 104, .95), 0 0 24px rgba(255, 219, 57, .7);
        transform: scale(1.16);
    }
    .st-key-game_difficulty_card { margin-top: 6vh !important; }
    .st-key-game_difficulty_card [data-testid="stHorizontalBlock"] {
        width: 67% !important;
        margin-left: .4rem !important;
    }
    .st-key-game_rank_0 button,
    .st-key-game_rank_1 button,
    .st-key-game_rank_2 button {
        width: 56px !important;
        min-width: 56px !important;
        height: 56px !important;
        min-height: 56px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        color: transparent !important;
        -webkit-text-fill-color: transparent !important;
        font-size: 0 !important;
        box-shadow: none !important;
        outline: none !important;
    }
    .st-key-game_rank_0 button *,
    .st-key-game_rank_1 button *,
    .st-key-game_rank_2 button * {
        color: transparent !important;
        -webkit-text-fill-color: transparent !important;
        font-size: 0 !important;
    }
    .st-key-game_rank_0 button:hover,
    .st-key-game_rank_1 button:hover,
    .st-key-game_rank_2 button:hover,
    .st-key-game_rank_0 button[data-testid="stBaseButton-primary"],
    .st-key-game_rank_1 button[data-testid="stBaseButton-primary"],
    .st-key-game_rank_2 button[data-testid="stBaseButton-primary"] {
        border-color: transparent !important;
        background: transparent !important;
        box-shadow: none !important;
    }
    .st-key-game_upload_card, .st-key-game_detection_card {
        padding: 1rem 1.25rem !important;
        margin: .8rem 0 !important;
        border-radius: 26px !important;
        background: rgba(221, 207, 204, .27) !important;
        border: 1px solid rgba(255, 245, 235, .1) !important;
        backdrop-filter: blur(3px);
    }
    .st-key-game_upload_card { margin-top: 1.4rem !important; }
    .st-key-game_upload_card [data-testid="stVerticalBlock"],
    .st-key-game_detection_card [data-testid="stVerticalBlock"] {
        gap: .55rem !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] small {
        color: #fff8f2 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        border-radius: 12px !important;
        height: 58px !important;
        min-height: 58px !important;
        padding: .4rem !important;
        box-sizing: border-box !important;
        background: rgba(255, 255, 255, .84) !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #281b1b !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: #eee7e3 !important;
        color: #281b1b !important;
        border: 0 !important;
        min-height: 30px !important;
        padding: .25rem .7rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] small {
        display: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #fff !important;
    }
    [data-testid="stSidebar"] .stButton button {
        border-radius: 16px !important;
        border: 1px solid rgba(255, 245, 235, .2) !important;
        background: rgba(218, 198, 196, .25) !important;
        color: #fff9f3 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
    }
    [data-testid="stSidebar"] .stButton button:hover,
    [data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {
        background: rgba(251, 228, 188, .26) !important;
        border-color: rgba(255, 247, 177, .95) !important;
        box-shadow: 0 0 12px 2px rgba(255, 248, 201, .7), 0 0 26px rgba(255, 234, 134, .45) !important;
    }
    [data-testid="stSidebar"] .st-key-game_rank_0 button,
    [data-testid="stSidebar"] .st-key-game_rank_1 button,
    [data-testid="stSidebar"] .st-key-game_rank_2 button,
    [data-testid="stSidebar"] .st-key-game_rank_0 button:hover,
    [data-testid="stSidebar"] .st-key-game_rank_1 button:hover,
    [data-testid="stSidebar"] .st-key-game_rank_2 button:hover,
    [data-testid="stSidebar"] .st-key-game_rank_0 button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .st-key-game_rank_1 button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .st-key-game_rank_2 button[data-testid="stBaseButton-primary"],
    [data-testid="stSidebar"] .st-key-game_rank_0 button:focus-visible,
    [data-testid="stSidebar"] .st-key-game_rank_1 button:focus-visible,
    [data-testid="stSidebar"] .st-key-game_rank_2 button:focus-visible {
        border: 1px solid transparent !important;
        background: transparent !important;
        box-shadow: none !important;
        outline: none !important;
    }
    .hero-banner {
        padding: .8rem 2.1rem !important;
        margin: 0 0 1.2rem !important;
        min-height: 90px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        text-align: left !important;
        border-radius: 30px !important;
        background: rgba(220, 207, 205, .31) !important;
        border: 1px solid rgba(255, 247, 237, .12);
        backdrop-filter: blur(4px);
        box-shadow: 0 8px 30px rgba(24, 0, 4, .18) !important;
    }
    .hero-banner h2 {
        font: 700 clamp(24px, 1.55vw, 34px)/1.25 'Inria Serif', Georgia, serif !important;
        text-shadow: 0 1px 3px rgba(15, 0, 3, .4);
    }
    .hero-banner p {
        margin: .15rem 0 0 !important;
        color: #fffaf6;
        font: 400 clamp(12px, .78vw, 16px)/1.35 'Inria Serif', Georgia, serif;
    }
    .st-key-arena_start_game, .st-key-toggle_cinema_view {
        margin: -.35rem 0 1rem !important;
    }
    .st-key-arena_start_game button, .st-key-toggle_cinema_view button {
        min-height: 48px !important;
        padding: .55rem 1.5rem !important;
        border: 1px solid rgba(255, 246, 181, .8) !important;
        border-radius: 24px !important;
        background: rgba(118, 76, 22, .52) !important;
        color: #fffbd0 !important;
        font: 700 clamp(15px, 1vw, 20px) 'Inria Serif', Georgia, serif !important;
        letter-spacing: .04em;
        text-shadow: 0 0 8px rgba(255, 244, 166, .8);
        box-shadow: 0 0 12px rgba(255, 230, 117, .45), inset 0 0 10px rgba(255, 244, 166, .12) !important;
        transition: transform .18s ease, box-shadow .18s ease, background .18s ease !important;
    }
    .st-key-arena_start_game button:hover:not(:disabled),
    .st-key-toggle_cinema_view button:hover:not(:disabled) {
        transform: translateY(-2px);
        background: rgba(151, 103, 29, .72) !important;
        box-shadow: 0 0 18px 3px rgba(255, 239, 155, .72), 0 0 34px rgba(255, 224, 91, .4) !important;
    }
    .st-key-arena_start_game button:disabled,
    .st-key-toggle_cinema_view button:disabled {
        opacity: .52;
        text-shadow: none;
        box-shadow: none !important;
        cursor: not-allowed;
    }
    [data-testid="stTabs"] [role="tab"] {
        color: #fffaf6 !important;
        font: 700 clamp(15px, 1.1vw, 23px) 'Inria Serif', Georgia, serif !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: #fff !important;
        text-shadow: 0 0 9px rgba(255, 239, 192, .9);
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background: #fff8ed !important;
        box-shadow: 0 0 8px rgba(255, 241, 202, .7);
    }
    [data-testid="stTabs"] [data-baseweb="tab-panel"] {
        padding: 1rem 1.4rem 1.5rem !important;
        border-radius: 0 0 28px 28px;
        background: rgba(222, 212, 205, .25) !important;
        border: 1px solid rgba(255, 248, 236, .09);
        backdrop-filter: blur(3px);
    }
    div[data-testid="stMetric"] {
        min-height: 78px;
        padding: 12px 18px !important;
        border: 1px solid rgba(255, 249, 232, .12) !important;
        border-radius: 28px !important;
        background: rgba(226, 214, 207, .34) !important;
        box-shadow: none !important;
    }
    div[data-testid="stMetricLabel"], div[data-testid="stMetricValue"] {
        color: #fffaf5 !important;
        font-family: 'Inria Serif', Georgia, serif !important;
    }
    div[data-testid="stMetricValue"] { font-size: clamp(20px, 1.4vw, 28px) !important; }
    .st-key-game-controls .stButton button {
        border-radius: 14px !important;
        font-family: 'Inria Serif', Georgia, serif !important;
    }
    [data-testid="stImage"] img { border-radius: 0 !important; }
    .game-image-placeholder {
        min-height: min(42vh, 440px);
        display: grid;
        place-items: center;
        background: rgba(239, 239, 239, .88);
        color: #201a1a;
        font: 400 1.4rem 'Inria Serif', Georgia, serif;
    }
    .game-empty-note {
        margin: 0 0 1rem;
        color: #fffaf5;
        text-align: center;
        font: 400 1.05rem 'Inria Serif', Georgia, serif;
        text-shadow: 0 1px 5px rgba(0, 0, 0, .65);
    }
    @media (max-width: 1000px) {
        [data-testid="stSidebar"]:not([data-collapsed="true"]) { width: 300px !important; min-width: 300px !important; }
        .block-container { padding: 3vh 1.5vw !important; }
        [data-testid="stTabs"] [data-baseweb="tab-panel"] { padding: .7rem !important; }
    }
    @media (max-width: 720px) {
        [data-testid="stSidebar"]:not([data-collapsed="true"]) { width: min(90vw, 300px) !important; min-width: min(90vw, 300px) !important; }
        [data-testid="stSidebar"] > div:first-child { position: relative !important; }
    }
</style>
"""

# --- SESSION STATE INITIALIZATION ---
def init_game_state():
    defaults = {
        "page": "start",
        "selected_difficulty": "Medium",
        "game_active": False,
        "game_over": False,
        "finished_remaining": None,
        "time_bonus": None,
        "cinema_mode": False,
        "start_time": None,
        "score": 0,
        "found_indices": set(),
        "wrong_click_notice": False,
        "hint_state": HintState(),
        "last_click": None,
        "round_generation": 0,
        "reveal_all": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_game_state()

def reset_round(start=True):
    st.session_state.game_active = start
    st.session_state.game_over = False
    st.session_state.finished_remaining = None
    st.session_state.time_bonus = None
    st.session_state.start_time = time.monotonic() if start else None
    st.session_state.score = 0
    st.session_state.found_indices = set()
    st.session_state.wrong_click_notice = False
    st.session_state.hint_state = HintState()
    st.session_state.round_generation += 1
    st.session_state.last_click = None
    st.session_state.reveal_all = False

def seconds_remaining(limit):
    if st.session_state.finished_remaining is not None:
        return st.session_state.finished_remaining
    if not st.session_state.game_active or st.session_state.start_time is None:
        return limit
    return max(0, ceil(limit - (time.monotonic() - st.session_state.start_time)))


@st.fragment(run_every=1)
def countdown(limit):
    remaining = seconds_remaining(limit)
    if remaining == 0 and not st.session_state.game_over:
        st.rerun()
    st.metric("Time Left", f"{remaining}s")


def parse_truth_boxes(raw_value, width, height):
    """Parse optional inclusive [x0, y0, x1, y1] ground-truth boxes."""
    if not raw_value.strip():
        return []
    boxes = json.loads(raw_value)
    if not isinstance(boxes, list):
        raise ValueError("Ground-truth boxes must be a JSON list.")
    for box in boxes:
        if (not isinstance(box, list) or len(box) != 4
                or any(type(value) is not int for value in box)):
            raise ValueError("Each box must contain four integer coordinates: [x0, y0, x1, y1].")
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 < width and 0 <= y0 <= y1 < height):
            raise ValueError("Ground-truth boxes must fit inside the uploaded images.")
    return boxes


@st.cache_data(show_spinner="Running preprocessing and V3 difference detection…")
def cached_detection(image_a_bytes, image_b_bytes, close_kernel_size, min_fragment_area):
    image_a = decode_png(image_a_bytes)
    image_b = decode_png(image_b_bytes)
    result = detect_game_pair(
        image_a, image_b, close_kernel_size=close_kernel_size, min_fragment_area=min_fragment_area,
    )
    result["target_ids"] = gameplay_target_ids(
        result["image_a"], result["image_b"], result["binary_mask"], result["boxes"]
    )
    result["hint_features"] = extract_hint_features(result)
    return result

# ==========================================
# PAGE 1: CLEAN & FUN STARTING LOBBY
# ==========================================
if st.session_state.page == "start":
    st.html(HOME_PAGE_STYLE)
    with st.container(key="home_scene"):
        with st.container(key="home_title"):
            st.markdown(
                '<div class="home-title">'
                '<span class="home-title-line">SPOT</span>'
                '<span class="home-title-line"><span class="home-title-the">THE</span> DIFFERENCE</span>'
                '</div>',
                unsafe_allow_html=True,
            )
        for difficulty, key in zip(DIFFICULTY_SETTINGS, ("easy", "mid", "hard"), strict=True):
            settings = DIFFICULTY_SETTINGS[difficulty]
            if st.button(
                f"{difficulty} · {settings['time_limit']}s", key=f"home_{key}",
                type="primary" if st.session_state.selected_difficulty == difficulty else "secondary",
            ):
                st.session_state.selected_difficulty = difficulty
                st.rerun()
        selected = st.session_state.selected_difficulty
        st.html(f'<p class="home-rules">{difficulty_rules(DIFFICULTY_SETTINGS[selected])}</p>')
        if st.button("START →", key="home_start"):
            st.session_state.page = "arena"
            st.rerun()

    st.stop()

# ==========================================
# PAGE 2: MAIN GAME & DIP ANALYSIS ARENA
# ==========================================

st.html(GAME_PAGE_STYLE)
if st.session_state.cinema_mode:
    st.html("""
    <style>
        [data-testid="stSidebar"] { display: none !important; }
        [data-testid="stMain"] { margin-left: 0 !important; }
        [data-testid="stMainBlockContainer"], .block-container {
            width: 100% !important;
            max-width: none !important;
            padding-left: 2.5vw !important;
            padding-right: 2.5vw !important;
        }
    </style>
    """)
st.sidebar.markdown('<div class="game-sidebar-title">SPOT THE DIFFERENCE</div>', unsafe_allow_html=True)

difficulty_names = list(DIFFICULTY_SETTINGS.keys())
difficulty_icons = ["🎄", "🦌", "❄️"]
with st.sidebar.container(key="game_difficulty_card"):
    rank_cols = st.columns(3, gap="small")
    for index, (rank_col, rank_key, icon) in enumerate(
        zip(rank_cols, difficulty_names, difficulty_icons)
    ):
        with rank_col:
            if st.button(
                icon,
                key=f"game_rank_{index}",
                type="primary" if st.session_state.selected_difficulty == rank_key else "secondary",
                width="stretch",
            ):
                st.session_state.selected_difficulty = rank_key
                st.rerun()
            selected_class = " is-selected" if st.session_state.selected_difficulty == rank_key else ""
            st.markdown(
                f'<div class="difficulty-label difficulty-label-{index}{selected_class}">{rank_key}</div>',
                unsafe_allow_html=True,
            )

difficulty = st.session_state.selected_difficulty
cfg = DIFFICULTY_SETTINGS[difficulty]

project_root = Path(__file__).resolve().parent
test_pairs_root = project_root / "data" / "independent_test" / "pairs"
test_pair_dirs = (
    sorted(path for path in test_pairs_root.iterdir()
           if path.is_dir() and (path / "image_a.png").is_file() and (path / "image_b.png").is_file())
    if test_pairs_root.exists() else []
)
demo_pairs = ("01-bird", "02-park", "04-big-ben", "05-harbor", "09-underwater")
demo_labels = {
    "01-bird": "🐦 The Little Bird",
    "02-park": "🌳 A Walk in the Park",
    "04-big-ben": "🕰️ London Calling",
    "05-harbor": "⚓ Harbor View",
    "09-underwater": "🐠 Under the Sea",
}


def demonstration_label(pair_id):
    if pair_id in demo_labels:
        return demo_labels[pair_id]
    slug = re.sub(r"^\d+[-_]+", "", pair_id)
    return re.sub(r"[-_]+", " ", slug).strip().title() or pair_id


source_choices = ["Upload a PNG pair", "Choose a demonstration pair"]
if test_pair_dirs:
    source_choices.append("Choose an unseen test pair")
file1 = file2 = None
pair_name = None
with st.sidebar.container(key="game_upload_card"):
    st.markdown('<div class="game-section-label">Upload Image Pair</div>', unsafe_allow_html=True)
    source_mode = (
        st.radio("Image source", source_choices, label_visibility="collapsed")
        if len(source_choices) > 1 else source_choices[0]
    )
    if source_mode != "Upload a PNG pair":
        if source_mode == "Choose a demonstration pair":
            pair_name = st.selectbox("Demonstration pair", demo_pairs, format_func=demonstration_label)
            pair_dir = project_root / "data" / "pairs" / pair_name
        else:
            pair_name = st.selectbox("Unseen test pair", [path.name for path in test_pair_dirs])
            pair_dir = test_pairs_root / pair_name
        try:
            image_a_bytes = (pair_dir / "image_a.png").read_bytes()
            image_b_bytes = (pair_dir / "image_b.png").read_bytes()
        except OSError:
            image_a_bytes = image_b_bytes = None
            st.error("The selected image pair could not be opened.")
    else:
        file1 = st.file_uploader("Image A", type=["png"], key="upload_image_a")
        file2 = st.file_uploader("Image B", type=["png"], key="upload_image_b")
        image_a_bytes = file1.getvalue() if file1 is not None else None
        image_b_bytes = file2.getvalue() if file2 is not None else None

has_image_pair = image_a_bytes is not None and image_b_bytes is not None
input_signature = None
if has_image_pair:
    input_signature = (hashlib.sha256(image_a_bytes).hexdigest(),
                       hashlib.sha256(image_b_bytes).hexdigest(), difficulty)
previous_signature = st.session_state.get("round_signature")
processing_locked = (
    st.session_state.game_active and not st.session_state.game_over
    and previous_signature is not None and previous_signature[:3] == input_signature
    and seconds_remaining(cfg["time_limit"]) > 0
    and len(st.session_state.found_indices) < st.session_state.get("round_target_count", 0)
)


def reset_processing_settings():
    st.session_state.processing_kernel = DEFAULT_PARAMS["close_kernel_size"]
    st.session_state.processing_area = DEFAULT_PARAMS["min_fragment_area"]


with st.sidebar.container(key="game_detection_card"):
    st.markdown('<div class="game-section-label">Detection</div>', unsafe_allow_html=True)
    st.caption("V3 R166 detects changes automatically and groups them into clickable regions.")
    st.caption("Region processing uses the same settings at every difficulty.")
    with st.expander("Advanced Processing Settings"):
        kernel_sizes = tuple(range(1, 22, 2))
        kernel = st.selectbox(
            "Morphological closing kernel size", kernel_sizes,
            index=kernel_sizes.index(DEFAULT_PARAMS["close_kernel_size"]),
            format_func=lambda size: f"{size} × {size}",
            key="processing_kernel", disabled=processing_locked,
            help="Controls how far closing can join fragments. A 1 × 1 kernel skips closing.",
        )
        area = st.number_input(
            "Minimum connected-component area (pixels)", min_value=1, max_value=500,
            value=DEFAULT_PARAMS["min_fragment_area"], step=1,
            key="processing_area", disabled=processing_locked,
            help="Drops isolated components smaller than this number of pixels.",
        )
        st.button("Reset to defaults", key="reset_processing", disabled=processing_locked,
                  on_click=reset_processing_settings)
        st.caption("Settings are locked during the round." if processing_locked
                   else "Adjust before starting a round. R166 detection stays fixed.")
if processing_locked:
    kernel, area = previous_signature[-2:]

if st.sidebar.button("‹  HOME", width="content", key="game_home"):
    reset_round(start=False)
    st.session_state.page = "start"
    st.rerun()

st.markdown(f"""
<div class="hero-banner">
    <h2 style="margin:0; color:white;">Visual Detective Arena</h2>
    <p>Find the differences hidden in the images. {difficulty} · {cfg['badge']}</p>
    <p>{difficulty_rules(cfg)}</p>
</div>
""", unsafe_allow_html=True)

if has_image_pair:
    round_signature = (*input_signature, kernel, area)
    if previous_signature != round_signature:
        st.session_state.round_signature = round_signature
        reset_round(start=False)

results = None
if has_image_pair:
    try:
        results = cached_detection(image_a_bytes, image_b_bytes, kernel, area)
    except (ValueError, TypeError, OSError, cv2.error) as error:
        st.error(str(error))
    if results is not None and not results["boxes"]:
        st.info("No differences were detected. Choose another image pair to start a round.")
else:
    st.session_state.round_signature = None
    reset_round(start=False)

start_game_col, cinema_view_col, _spacer = st.columns([1.1, 1.35, 3.5])
with start_game_col:
    if st.button(
        "↻ RESTART ROUND" if st.session_state.game_active else "▶ START GAME",
        key="arena_start_game", width="content", type="primary",
        disabled=results is None or not results["boxes"],
    ):
        st.session_state.round_target_count = len(set(results["target_ids"]))
        reset_round()
        st.rerun()
with cinema_view_col:
    cinema_label = "⤢ EXIT CINEMA VIEW" if st.session_state.cinema_mode else "⛶ EXPAND IMAGES"
    if st.button(
        cinema_label, key="toggle_cinema_view", width="content", type="secondary",
    ):
        st.session_state.cinema_mode = not st.session_state.cinema_mode
        st.rerun()

if image_a_bytes is None or image_b_bytes is None:
    st.caption("Upload both images to begin the round.")
    empty_game, empty_tech = st.tabs(["Playable Detective Game", "DIP Pipeline & Technical Analysis"])
    with empty_game:
        empty_metrics = st.columns(4)
        empty_metrics[0].metric("Score", "0 pts")
        empty_metrics[1].metric("Found", "0 / —")
        empty_metrics[2].metric("Time Left", f"{cfg['time_limit']}s")
        empty_metrics[3].metric("Rank", difficulty)
        empty_a, empty_b = st.columns(2, gap="medium")
        with empty_a:
            st.markdown('<div class="game-image-placeholder">Image A</div>', unsafe_allow_html=True)
        with empty_b:
            st.markdown('<div class="game-image-placeholder">Image B</div>', unsafe_allow_html=True)
    with empty_tech:
        st.markdown("### Integrated preprocessing and V3 detection")
        st.caption("Detection maps and quantitative analysis will appear here after an image pair is loaded.")
    st.stop()

if results is None:
    st.stop()

img1_bgr = results["image_a"]
img2_bgr = results["image_b"]
boxes = results["boxes"]
target_ids = results["target_ids"]
unique_targets = tuple(dict.fromkeys(target_ids))
total_diffs = len(unique_targets)

if source_mode == "Upload a PNG pair" and file1 is not None and file2 is not None:
    with st.sidebar.expander("Add this pair to the unseen test set"):
        new_pair_id = st.text_input("Pair folder name", placeholder="10-new-scene", key="new_pair_id")
        truth_boxes_json = st.text_area(
            "Optional real-difference boxes (JSON)",
            placeholder='[[x0, y0, x1, y1], [x0, y0, x1, y1]]',
            help="Separate ground truth only. Coordinates are zero-based and endpoints are inclusive.",
            key="truth_boxes_json",
        )
        if st.button("Save original PNG pair", width="stretch", key="save_test_pair"):
            try:
                source_a = decode_png(image_a_bytes)
                if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", new_pair_id.strip()):
                    raise ValueError("Pair name must use lowercase letters, numbers, and single hyphens.")
                truth_boxes = parse_truth_boxes(truth_boxes_json, source_a.shape[1], source_a.shape[0])
                if truth_boxes and (project_root / "data" / "independent_test" / "annotations" / new_pair_id.strip()).exists():
                    raise FileExistsError("Ground-truth annotations already exist for that pair name.")
                saved_dir = save_independent_pair(
                    test_pairs_root, new_pair_id.strip(), image_a_bytes, image_b_bytes,
                )
                if truth_boxes:
                    from evaluation.annotation_data import Annotation, Case, save as save_annotation

                    actions = [
                        {
                            "kind": "box", "layer": "difference",
                            "region": f"difference-{index:02d}", "radius": 5,
                            "points": [[x0, y0], [x1, y1]],
                        }
                        for index, (x0, y0, x1, y1) in enumerate(truth_boxes, start=1)
                    ]
                    annotation_case = Case(
                        new_pair_id.strip(), saved_dir,
                        project_root / "data" / "independent_test" / "annotations" / new_pair_id.strip(),
                        integrated=True,
                    )
                    save_annotation(
                        annotation_case,
                        Annotation(source_a.shape[:2], actions, status="complete"),
                        status="complete",
                    )
                st.success(f"Saved untouched PNGs under data/independent_test/pairs/{new_pair_id.strip()}/")
                if truth_boxes:
                    st.caption(f"Saved {len(truth_boxes)} ground-truth regions separately from V3 detections.")
            except (ValueError, TypeError, OSError, json.JSONDecodeError) as error:
                st.error(str(error))

# --- TABS: GAME MODE VS TECHNICAL ANALYSIS ---
tab_game, tab_tech = st.tabs(["🎮 Playable Detective Game", "🔬 DIP Pipeline & Technical Analysis"])

with tab_game:
    policy = HINT_POLICIES[cfg["hint_mode"]]
    features = results["hint_features"]
    hint_active = (st.session_state.game_active and not st.session_state.game_over
                   and seconds_remaining(cfg["time_limit"]) > 0)
    found = st.session_state.found_indices
    ctrl_col1, ctrl_col2 = st.columns(2)
    with ctrl_col1:
        state = st.session_state.hint_state
        target, stage, reason = next_hint(state, policy, features, found, hint_active)
        move_target, move_stage, _ = next_hint(state, policy, features, found, hint_active, move=True)
        purchase = st.button(
            f"Hint | Stage {stage} (-{policy.costs[stage - 1]} pts)" if stage else "Hint",
            key="request_hint", width="stretch", disabled=target is None,
        )
        move = target is None and move_target is not None and st.button(
            f"Hint another target | Stage {move_stage} (-{policy.costs[move_stage - 1]} pts)",
            key="move_hint", width="stretch",
        )
        if purchase or move:
            hint_active = hint_active and seconds_remaining(cfg["time_limit"]) > 0
            state, score, _ = request_hint(
                state, policy, features, found, hint_active, st.session_state.score, move=move,
            )
            st.session_state.hint_state = state
            st.session_state.score = score
            st.rerun()
        visible_stage = state.stage(state.active) if hint_active and state.active not in found else 0
        st.caption(f"Hints remaining: {policy.allowance - state.used} | Current stage: {visible_stage or 'none'}")
        if reason:
            st.caption(reason)
    with ctrl_col2:
        if st.button("👁️ Reveal Answers", width="stretch"):
            st.session_state.reveal_all = True
            st.session_state.finished_remaining = seconds_remaining(cfg["time_limit"])
            st.session_state.game_over = True
            st.rerun()
    time_left = seconds_remaining(cfg["time_limit"])
    if time_left == 0 and st.session_state.game_active and not st.session_state.game_over:
        st.session_state.finished_remaining = 0
        st.session_state.game_over = True
        st.session_state.reveal_all = True

    if st.session_state.time_bonus is not None:
        st.success(
            f"🎉 Case Solved! All {total_diffs} differences found! "
            f"Time Bonus: +{st.session_state.time_bonus} pts"
        )
    elif st.session_state.game_over and time_left == 0 and len(st.session_state.found_indices) < total_diffs:
        st.error(f"⏰ Time's Up! You found {len(st.session_state.found_indices)}/{total_diffs} differences. Remaining answers revealed below.")

    # Scoreboard Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Score", f"{st.session_state.score} pts")
    m2.metric("Found", f"{len(st.session_state.found_indices)} / {total_diffs}")
    with m3:
        if st.session_state.game_active and not st.session_state.game_over:
            countdown(cfg["time_limit"])
        else:
            st.metric("Time Left", f"{time_left}s")
    m4.metric("Rank", difficulty)

    st.divider()

    hint_outlines = ()
    with st.container(key="hint_message"):
        if visible_stage and not st.session_state.game_over:
            feature = features[state.active]
            st.info(hint_message(feature, visible_stage))
            if visible_stage == 3:
                hint_outlines = feature.outlines
        elif hint_active:
            st.info("Use Hint for a location clue. Later stages provide more detail.")
    if st.session_state.wrong_click_notice:
        st.toast(f"That was not a difference. Penalty: up to {cfg['miss_penalty']} points.")
        st.session_state.wrong_click_notice = False
    if st.session_state.reveal_all:
        st.caption("Green circles mark found differences. Red circles mark missed differences.")
    else:
        st.caption("Click a difference on either image. Each discovery is marked on both.")

    # Both panels use native-size BGR data in Image A's registered coordinate frame.
    # The browser reports actual CSS dimensions; no second warp is needed for B.
    height, width = img1_bgr.shape[:2]
    active = st.session_state.game_active and not st.session_state.game_over
    event = game_canvas(
        images={"a": canvas_png(img1_bgr), "b": canvas_png(img2_bgr)},
        markers=feedback_markers(boxes, st.session_state.found_indices,
                                 st.session_state.reveal_all, img1_bgr.shape, target_ids=target_ids),
        hints=hint_outlines, enabled=active, height=height, width=width,
        key=f"game_canvas_{st.session_state.round_generation}", default=None,
    )
    if active and isinstance(event, dict) and isinstance(event.get("id"), str):
        if event["id"] != st.session_state.last_click:
            click_time_left = seconds_remaining(cfg["time_limit"])
            if click_time_left == 0:
                st.rerun()
            st.session_state.last_click = event["id"]
            found, score, outcome = score_click(
                event, img1_bgr.shape, boxes, st.session_state.found_indices,
                st.session_state.score, hit_points=cfg["hit_points"], miss_penalty=cfg["miss_penalty"],
                target_ids=target_ids,
            )
            if outcome in ("found", "miss"):
                st.session_state.found_indices = found
                st.session_state.score = score
                st.session_state.wrong_click_notice = outcome == "miss"
                if len(found) == total_diffs:
                    st.session_state.time_bonus = click_time_left * 5
                    st.session_state.score += st.session_state.time_bonus
                    st.session_state.finished_remaining = click_time_left
                    st.session_state.game_over = True
                    st.balloons()
                st.rerun()

with tab_tech:
    if st.session_state.game_active and not st.session_state.game_over:
        st.caption("Detection maps are available after the round.")
        st.stop()
    st.subheader("Integrated preprocessing and V3 detection")
    st.caption("Naz’s preprocessing runs before the fixed V3 R166 detector. Clickable regions come from Sümeyra’s Region Processing module.")

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("**1. V3 weighted LAB evidence**")
        difference_display = cv2.normalize(results["difference_map"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        st.image(difference_display, width="stretch", alt="V3 weighted LAB difference map")
    with t2:
        st.markdown("**2. V3 mask with automatic grouping**")
        st.image(results["grouped_mask"], width="stretch", alt="V3 binary mask grouped for gameplay")
    with t3:
        st.markdown("**3. Detected candidate regions**")
        final_vis = results["image_b"].copy()
        for (bx, by, bw, bh) in boxes:
            cv2.rectangle(final_vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
        st.image(cv2.cvtColor(final_vis, cv2.COLOR_BGR2RGB), width="stretch", alt="Aligned image B with detected regions")

    changed_pixels = np.count_nonzero(results["grouped_mask"])
    total_pixels = np.count_nonzero(results["valid_overlap"])
    change_ratio = (changed_pixels / total_pixels) * 100

    st.markdown("### Quantitative Analysis")
    q1, q2, q3 = st.columns(3)
    q1.metric("Detected Difference Regions", len(boxes))
    q2.metric("Changed Pixel Ratio", f"{change_ratio:.2f}%")
    q3.metric("Final LAB Threshold", f"{results['final_threshold']:.2f}")
    st.caption(
        f"Alignment: {results['alignment_method']} · "
        f"V3 threshold: {results['final_threshold']:.2f} LAB · "
        f"Grouped with Region Processing"
    )
