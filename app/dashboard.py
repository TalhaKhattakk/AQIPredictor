"""LahoreHawa dashboard: shows our own HTML page (app/page) with the latest data from Hopsworks."""

import base64
import json
import os
import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path[:0] = [str(APP), str(APP.parent / "src")]

import page_data  # noqa: E402
from latest import Latest  # noqa: E402
from agentweather import store  # noqa: E402

# the page fills the window and scrolls by itself
FULL_SCREEN = """<style>
header, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
[data-testid="stMainBlockContainer"] { padding: 0 !important; max-width: none !important; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }
[data-testid="stMain"] { overflow: hidden !important; }
iframe { display: block; width: 100% !important; height: 100dvh !important; border: 0; }
</style>"""


def use_streamlit_secrets():
    """On Streamlit Cloud the keys come from its secrets, on a PC from .env."""
    try:
        for name in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"):
            if name in st.secrets:
                os.environ[name] = st.secrets[name]
    except FileNotFoundError:
        pass


def collect():
    try:
        return page_data.collect()
    except Exception:
        store._project.cache_clear()  # the login can expire when the app runs for days
        return page_data.collect()


@st.cache_resource(show_spinner=False)
def latest():
    """One copy of the data for all visitors."""
    return Latest(collect)


def fill(name, **parts):
    """A page from app/page with its styles, photo and the given parts put in."""
    def read(file):
        return (APP / "page" / file).read_text(encoding="utf-8")

    photo = base64.b64encode((APP / "page" / "lahore.jpg").read_bytes()).decode()
    page = read(name).replace("/* style.css */", read("style.css")).replace("/* page.js */", read("page.js"))
    page = page.replace('src="lahore.jpg"', f'src="data:image/jpeg;base64,{photo}"')
    for part, text in parts.items():
        page = page.replace(f"<!-- {part} -->", text).replace(f"/* {part} */", text)
    return page


def message(title, text, state="loading"):
    return fill("loading.html", title=title, text=text, state=state)


def build(data):
    # "<" is escaped so no text in the data can close the script tag
    return fill("index.html", data=json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


st.set_page_config(page_title="LahoreHawa", page_icon=":material/air:", layout="wide")
use_streamlit_secrets()
st.html(FULL_SCREEN)
screen = st.empty()
if not latest().ready():
    screen.iframe(message("Loading the latest data", "This can take up to a minute."), height=900)
try:
    html = build(latest().get())
except Exception as exc:
    print(f"dashboard: {type(exc).__name__}: {exc}", file=sys.stderr)
    html = message("The data could not be loaded", "Please try again in a few minutes.", "failed")
screen.iframe(html, height=900)
