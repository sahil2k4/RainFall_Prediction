import streamlit as st
import pandas as pd
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from streamlit_lottie import st_lottie
import requests
import time
from sklearn.ensemble import RandomForestRegressor
import streamlit as st
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Page configuration with dark theme
# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indian Rainfall Analysis & Prediction",
    page_title="MonsoonIQ · Indian Rainfall Analytics & Forecast",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/rainfall-analysis',
        'Report a bug': "https://github.com/yourusername/rainfall-analysis/issues",
        'About': "# Indian Rainfall Analysis Dashboard\nThis is a modern dashboard for analyzing and predicting rainfall patterns in India."
    }
        "Get Help": "https://github.com/sahil2k4/RainFall_Prediction",
        "Report a bug": "https://github.com/sahil2k4/RainFall_Prediction/issues",
        "About": (
            "# MonsoonIQ · Indian Rainfall Analysis & Forecast\n"
            "Professional meteorological analytics & machine learning dashboard "
            "built on IMD subdivision rainfall records."
        ),
    },
)

# Modern dark theme CSS
st.markdown("""
# ---------------------------------------------------------------------------
# Design Tokens & Custom CSS
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": "#0B1120",
