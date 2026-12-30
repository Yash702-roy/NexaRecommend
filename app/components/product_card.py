"""Accessible compact rendering for API-returned recommendation rows."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st


def render_product_card(
    product: Mapping[str, Any], *, score_label: str, score_format: str = ".4f"
) -> None:
    """Render a product using only fields supplied by the FastAPI response."""
    rank = product.get("rank", "—")
    title = product.get("title") or "Title unavailable"
    product_id = product.get("product_id", "—")
    score = product.get(score_label)
    left, body, right = st.columns([0.12, 0.62, 0.26], vertical_alignment="center")
    left.markdown(f"### {rank}")
    with body:
        st.markdown(f"**{title}**")
        st.caption(f"parent_asin: `{product_id}`")
        if "contributing_models" in product:
            models = product["contributing_models"]
            st.caption("Contributing recommenders: " + (", ".join(models) if models else "none reported"))
    if isinstance(score, (int, float)):
        right.metric(score_label.replace("_", " ").title(), format(score, score_format))


def render_results(products: list[dict[str, Any]], *, score_label: str, score_format: str = ".4f") -> None:
    if not products:
        st.info("The API returned no recommendations for this request.")
        return
    for product in products:
        with st.container(border=True):
            render_product_card(product, score_label=score_label, score_format=score_format)
