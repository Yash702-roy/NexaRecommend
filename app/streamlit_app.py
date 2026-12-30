"""NexaRecommend Streamlit dashboard homepage."""

from __future__ import annotations

import streamlit as st

from app.services.streamlit_client import get_api_client


st.set_page_config(
    page_title="NexaRecommend | Beauty recommendations",
    page_icon="✨",
    layout="wide",
)


st.title("NexaRecommend")
st.subheader("Intelligent Hybrid Recommendation Engine")
st.write(
    "Explore beauty products with popularity, content similarity, personalized hybrid "
    "recommendations, and SVD rating predictions powered by the NexaRecommend API."
)

client = get_api_client()
try:
    health = client.health()
    if health["models_loaded"]:
        st.success(f"Recommendation API is ready · {client.base_url}")
    else:
        st.warning(f"API is online, but its recommendation models are not ready. {health.get('message') or ''}")
except Exception as error:  # frontend remains usable enough to explain backend status
    st.error(f"Recommendation API is unavailable. {error}")

st.markdown("### Choose a recommendation tool")
popular, similar = st.columns(2)
with popular:
    st.page_link("pages/1_Popular_Products.py", label="Popular products", icon="🔥")
    st.caption("Browse products ranked by the popularity model.")
with similar:
    st.page_link("pages/2_Similar_Products.py", label="Similar products", icon="🔎")
    st.caption("Find products related to a parent_asin you provide.")
personalized, rating = st.columns(2)
with personalized:
    st.page_link("pages/3_Personalized_Recommendations.py", label="For you", icon="🧭")
    st.caption("Request hybrid recommendations for a known user ID.")
with rating:
    st.page_link("pages/4_Rating_Prediction.py", label="Rating prediction", icon="⭐")
    st.caption("See an SVD estimate for a supported user-product pair.")

st.markdown("### Getting started")
st.markdown(
    "1. Start the FastAPI backend and wait for model loading to finish.\n"
    "2. Pick a tool from the navigation menu.\n"
    "3. Enter the requested user ID or `parent_asin`, then choose a result limit.\n\n"
    "The frontend sends requests to FastAPI; recommendation logic stays in the backend. "
    "Personalized results require an existing user with usable interaction history."
)
st.caption("Backend URL can be set with the NEXARECOMM_API_URL environment variable.")
