"""Cached API client shared by the Streamlit homepage and feature pages."""

import streamlit as st

from app.services.api_client import NexaRecommendAPIClient


@st.cache_resource
def get_api_client() -> NexaRecommendAPIClient:
    return NexaRecommendAPIClient()
