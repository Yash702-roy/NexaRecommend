"""Popularity-ranked product browser."""

import streamlit as st

from app.components.product_card import render_results
from app.services.api_client import APIClientError
from app.services.streamlit_client import get_api_client


st.title("Popular products")
st.write("See products ranked by the backend's Bayesian popularity recommender.")
limit = st.slider("Number of products", min_value=1, max_value=50, value=10, key="popular_limit")
if st.button("Load popular products", type="primary"):
    with st.spinner("Loading popular products…"):
        try:
            results = get_api_client().popular_products(limit)
            render_results(results, score_label="score", score_format=".4f")
        except APIClientError as error:
            st.error(str(error))
        except ValueError as error:
            st.error(str(error))
