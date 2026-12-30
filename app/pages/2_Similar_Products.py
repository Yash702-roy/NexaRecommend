"""Product similarity lookup."""

import streamlit as st

from app.components.product_card import render_results
from app.services.api_client import APIClientError
from app.services.streamlit_client import get_api_client


st.title("Similar products")
st.write("Enter a product's `parent_asin` to find products with similar catalog text.")
with st.form("similar_products_form"):
    parent_asin = st.text_input("Product parent_asin", placeholder="Example: B00H3WGN9K")
    limit = st.slider("Number of similar products", min_value=1, max_value=50, value=10)
    submitted = st.form_submit_button("Find similar products", type="primary")
if submitted:
    try:
        with st.spinner("Finding similar products…"):
            results = get_api_client().similar_products(parent_asin, limit)
        render_results(results, score_label="similarity", score_format=".4f")
    except APIClientError as error:
        if getattr(error, "status_code", None) == 404:
            st.warning("That parent_asin was not found in the available product catalog.")
        else:
            st.error(str(error))
    except ValueError as error:
        st.error(str(error))
