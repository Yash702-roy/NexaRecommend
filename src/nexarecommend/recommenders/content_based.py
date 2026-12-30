"""Sparse TF-IDF item-to-item recommendations from product metadata text."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer


MISSING_TEXT_TOKENS = {"none", "null", "nan"}
RESULT_COLUMNS = ["rank", "parent_asin", "title", "similarity"]
CANDIDATE_TEXT_FIELDS = ("title", "description", "features", "brand", "store", "categories")
NON_CONTENT_FIELDS = {
    "asin",
    "average_rating",
    "parent_asin",
    "rating",
    "rating_number",
    "review_text",
    "review_texts",
    "text",
    "user_id",
}


def _normalize_text_value(value: Any) -> str:
    """Convert observed scalar/list text to text without inventing content."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = value.strip()
        return "" if not text or text.casefold() in MISSING_TEXT_TOKENS else text
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(
            text for item in value if (text := _normalize_text_value(item))
        )
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    return ""


def _field_quality(series: pd.Series) -> dict[str, int]:
    nulls = 0
    blanks = 0
    literal_missing = 0
    empty_lists = 0
    usable_values = 0
    for value in series:
        if value is None:
            nulls += 1
            continue
        if isinstance(value, str):
            if not value.strip():
                blanks += 1
            elif value.strip().casefold() in MISSING_TEXT_TOKENS:
                literal_missing += 1
            else:
                usable_values += 1
            continue
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                empty_lists += 1
            elif _normalize_text_value(value):
                usable_values += 1
            continue
        try:
            if bool(pd.isna(value)):
                nulls += 1
        except (TypeError, ValueError):
            pass
    return {
        "null": nulls,
        "blank_string": blanks,
        "literal_missing_string": literal_missing,
        "empty_list": empty_lists,
        "usable_value": usable_values,
    }


class ContentBasedRecommender:
    """Recommend similar products from sparse TF-IDF metadata vectors.

    The model is item-to-item and is not personalized. Each product is
    represented by concatenated text from configured metadata fields. With
    L2-normalized TF-IDF vectors, a sparse row-by-matrix dot product gives the
    cosine similarities for only the requested source product.
    """

    def __init__(
        self,
        text_fields: Sequence[str] = ("title", "description", "features", "store"),
        vectorizer_params: Mapping[str, Any] | None = None,
        top_n: int = 10,
    ) -> None:
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        if not text_fields or any(not isinstance(field, str) or not field for field in text_fields):
            raise ValueError("text_fields must contain at least one non-empty field name")
        forbidden_fields = sorted(set(text_fields) & NON_CONTENT_FIELDS)
        if forbidden_fields:
            raise ValueError(
                f"Identifier, rating, and review fields cannot be content inputs: {forbidden_fields}"
            )
        self.text_fields = tuple(text_fields)
        self.top_n = top_n
        self.vectorizer_params = dict(
            vectorizer_params
            or {
                "lowercase": True,
                "stop_words": "english",
                "ngram_range": (1, 2),
                "min_df": 2,
                "max_df": 0.98,
                "max_features": 200_000,
                "sublinear_tf": True,
                "norm": "l2",
            }
        )
        if "ngram_range" in self.vectorizer_params:
            self.vectorizer_params["ngram_range"] = tuple(
                self.vectorizer_params["ngram_range"]
            )
        self.vectorizer_: TfidfVectorizer | None = None
        self.tfidf_matrix_: csr_matrix | None = None
        self._catalog: pd.DataFrame | None = None
        self._row_by_parent_asin: dict[str, int] | None = None
        self.diagnostics_: dict[str, Any] | None = None

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ContentBasedRecommender":
        """Create a model from a JSON config with fields and TF-IDF settings."""
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return cls(
            text_fields=config["text_fields"],
            vectorizer_params=config["tfidf"],
            top_n=config.get("top_n", 10),
        )

    @property
    def is_fitted(self) -> bool:
        return self.tfidf_matrix_ is not None and self._catalog is not None

    def fit(self, metadata: pd.DataFrame) -> "ContentBasedRecommender":
        """Build a sparse TF-IDF matrix from catalog metadata only."""
        if "parent_asin" not in metadata.columns:
            raise ValueError("Metadata is missing required identifier column 'parent_asin'")
        if metadata["parent_asin"].isna().any():
            raise ValueError("Metadata contains null parent_asin values")
        if metadata["parent_asin"].duplicated().any():
            raise ValueError("Metadata parent_asin values must be unique")
        if metadata["parent_asin"].map(
            lambda value: not isinstance(value, str) or not value.strip()
        ).any():
            raise ValueError("Metadata parent_asin values must be non-empty strings")

        selected_fields = [field for field in self.text_fields if field in metadata.columns]
        field_diagnostics = {
            field: _field_quality(metadata[field])
            for field in CANDIDATE_TEXT_FIELDS
            if field in metadata.columns
        }
        field_values = [metadata[field].tolist() for field in selected_fields]
        documents: list[str] = []
        for row_index in range(len(metadata)):
            parts = [
                text
                for values in field_values
                if (text := _normalize_text_value(values[row_index]))
            ]
            documents.append(" ".join(parts))

        vectorizer = TfidfVectorizer(**self.vectorizer_params)
        if any(document for document in documents):
            try:
                matrix = vectorizer.fit_transform(documents).tocsr()
                fitted_vectorizer: TfidfVectorizer | None = vectorizer
            except ValueError as error:
                if "empty vocabulary" not in str(error).casefold():
                    raise
                matrix = csr_matrix((len(metadata), 0), dtype=np.float64)
                fitted_vectorizer = None
        else:
            matrix = csr_matrix((len(metadata), 0), dtype=np.float64)
            fitted_vectorizer = None

        catalog_columns = ["parent_asin"]
        if "title" in metadata.columns:
            catalog_columns.append("title")
        catalog = metadata[catalog_columns].reset_index(drop=True).copy()
        if "title" not in catalog.columns:
            catalog["title"] = pd.NA

        vectorized_rows = np.asarray(matrix.getnnz(axis=1)).ravel()
        self.vectorizer_ = fitted_vectorizer
        self.tfidf_matrix_ = matrix
        self._catalog = catalog
        self._row_by_parent_asin = {
            parent_asin: index
            for index, parent_asin in enumerate(catalog["parent_asin"].tolist())
        }
        self.diagnostics_ = {
            "product_count": int(len(metadata)),
            "selected_text_fields": selected_fields,
            "configured_text_fields_absent_from_metadata": [
                field for field in self.text_fields if field not in metadata.columns
            ],
            "candidate_text_fields_absent_from_metadata": [
                field for field in CANDIDATE_TEXT_FIELDS if field not in metadata.columns
            ],
            "field_quality": field_diagnostics,
            "products_with_usable_text": int(sum(bool(document) for document in documents)),
            "products_without_usable_text": int(sum(not document for document in documents)),
            "products_with_nonzero_tfidf_vectors": int(np.count_nonzero(vectorized_rows)),
            "vocabulary_size": int(matrix.shape[1]),
            "matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
            "matrix_nnz": int(matrix.nnz),
            "matrix_data_bytes": int(matrix.data.nbytes),
            "matrix_indices_bytes": int(matrix.indices.nbytes),
            "matrix_indptr_bytes": int(matrix.indptr.nbytes),
            "matrix_total_storage_bytes": int(
                matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            ),
            "similarity_method": "sparse cosine similarity for one requested source row at a time",
            "catalog_rating_aggregates_used": False,
        }
        return self

    def recommend_similar(
        self,
        parent_asin: str,
        n: int | None = None,
    ) -> pd.DataFrame:
        """Return the nearest catalog products for a source parent ASIN.

        Only one sparse source row is multiplied by the sparse catalog matrix.
        Zero-similarity products are omitted because they share no retained
        TF-IDF terms. A product with no usable vector returns an empty result.
        """
        if not self.is_fitted:
            raise RuntimeError("Call fit(metadata) before recommend_similar")
        if n is None:
            n = self.top_n
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if parent_asin not in self._row_by_parent_asin:
            raise KeyError(f"Unknown parent_asin: {parent_asin}")

        source_index = self._row_by_parent_asin[parent_asin]
        source = self.tfidf_matrix_.getrow(source_index)
        if source.nnz == 0:
            return pd.DataFrame(columns=RESULT_COLUMNS)

        similarities = (source @ self.tfidf_matrix_.T).tocsr()
        candidate_indices = similarities.indices
        scores = similarities.data
        keep = (candidate_indices != source_index) & (scores > 0.0)
        if not np.any(keep):
            return pd.DataFrame(columns=RESULT_COLUMNS)

        result = self._catalog.iloc[candidate_indices[keep]][["parent_asin", "title"]].copy()
        result["similarity"] = scores[keep].astype(float)
        result = result.sort_values(
            ["similarity", "parent_asin"],
            ascending=[False, True],
            kind="mergesort",
        ).head(n)
        result.insert(0, "rank", range(1, len(result) + 1))
        return result[RESULT_COLUMNS].reset_index(drop=True)
