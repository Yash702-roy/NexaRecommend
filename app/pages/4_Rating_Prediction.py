"""SVD user-product rating prediction."""

import streamlit as st

from app.services.api_client import APIClientError
from app.services.streamlit_client import get_api_client


st.title("Rating prediction")
st.write(
    "Request the SVD model's predicted rating for a supported user and product. "
    "This is a model prediction, not an actual customer rating."
)
with st.form("rating_prediction_form"):
    user_id = st.text_input("User ID", placeholder="Enter a known user ID")
    parent_asin = st.text_input("Product parent_asin", placeholder="Enter a known parent_asin")
    submitted = st.form_submit_button("Predict rating", type="primary")
if submitted:
    try:
        with st.spinner("Predicting rating…"):
            prediction = get_api_client().predict_rating(user_id, parent_asin)
        st.metric("Predicted rating", f"{prediction['predicted_rating']:.2f} / 5")
        st.caption(
            f"User `{prediction['user_id']}` · parent_asin `{prediction['product_id']}` · "
            "model output, not a review"
        )
    except APIClientError as error:
        if getattr(error, "status_code", None) == 404:
            st.warning("The model cannot predict this user-product pair. Check that both IDs are supported.")
        else:
            st.error(str(error))
    except ValueError as error:
        st.error(str(error))
