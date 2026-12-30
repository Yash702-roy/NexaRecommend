"""Personalized hybrid recommendation lookup."""

import streamlit as st

from app.components.product_card import render_results
from app.services.api_client import APIClientError
from app.services.streamlit_client import get_api_client


st.title("Personalized recommendations")
st.write(
    "Enter a user ID known to the review data. Results depend on that user's available "
    "interaction history; products already rated by the user are excluded by the backend."
)
with st.form("personalized_form"):
    user_id = st.text_input("User ID", placeholder="Enter a known user ID")
    limit = st.slider("Number of recommendations", min_value=1, max_value=50, value=10)
    submitted = st.form_submit_button("Get recommendations", type="primary")
if submitted:
    try:
        with st.spinner("Building personalized recommendations…"):
            results = get_api_client().personalized_recommendations(user_id, limit)
        render_results(results, score_label="hybrid_score", score_format=".4f")
    except APIClientError as error:
        if getattr(error, "status_code", None) == 404:
            st.warning("This user was not found or does not have usable recommendation history.")
        else:
            st.error(str(error))
    except ValueError as error:
        st.error(str(error))
