# NexaRecommend

NexaRecommend is an intelligent hybrid recommendation engine for the Amazon Reviews 2023 **All_Beauty** data. The project is being built in milestones so each data and modeling decision can be inspected and reproduced.

## Current status

Milestones 1–12 are implemented. The project includes data inspection and preprocessing, four recommendation approaches, hybrid ranking, offline evaluation, a FastAPI service, a Streamlit interface, Docker deployment, and MLflow/DVC integration. Final testing and GitHub preparation are in progress.

## Project layout

```text
NexaRecommend/
├── data/                  # Local data; ignored by Git
│   ├── raw/
│   └── processed/
├── notebooks/             # Exploratory and dataset inspection notebooks
├── src/nexarecommend/
│   ├── data/              # Loading, validation, and preprocessing
│   ├── recommenders/      # Popularity, content, collaborative, and hybrid methods
│   ├── evaluation/        # Split strategy and ranking metrics
│   └── api/               # FastAPI application and schemas
└── tests/                 # Automated tests
```

The Streamlit interface, model artifacts, and deployment configuration will be added in their respective milestones.

## Popularity baseline

`PopularityRecommender` ranks products by a Bayesian smoothed rating based on review counts and mean ratings. Its product key is `parent_asin`; catalog `average_rating` and `rating_number` are deliberately ignored because they may include held-out review data. Pass only training reviews when fitting for later offline evaluation. Null training ratings are excluded and counted in `fit_diagnostics_`; invalid non-null ratings are rejected. If every rating is null, fitting fails with the excluded count. The optional `exclude_parent_asins` argument removes products already known to a user; with no history, the global ranking provides the cold-start result. Reviewed products without metadata remain in results with a null title, and duplicate metadata parent keys are rejected to prevent row multiplication.

The default `prior_weight=10` gives the global training mean the same score weight as ten reviews. This moderates small-sample ratings while letting products with more review evidence move toward their own mean. It is a Bayesian smoothing strength, not a minimum review-count cutoff or percentile threshold. `configs/popularity.json` makes the weight and top-N report size configurable.

```python
import pandas as pd
from nexarecommend.recommenders.popularity import PopularityRecommender

training_reviews = pd.read_parquet("data/processed/reviews.parquet")
metadata = pd.read_parquet("data/processed/metadata.parquet")
model = PopularityRecommender.from_config("configs/popularity.json").fit(training_reviews, metadata)
recommendations = model.recommend(10, exclude_parent_asins={"KNOWN_PARENT_ASIN"})
```

Each result includes rank, parent ID, title, training interaction count, average rating, smoothed score, and a text explanation. This is a non-personalized baseline; user-specific behavior is limited to excluding already known products.

Generate a deterministic report from the configured processed training data, including input hashes, data-quality counts, model parameters, and the top 10 recommendations:

```powershell
python -m nexarecommend.recommenders.popularity_report
```

## Content-based item similarity

`ContentBasedRecommender` creates one text document per product from the configured metadata fields and returns similar products for a selected `parent_asin`. It is an item-to-item similarity model, not a personalized user recommender. The actual processed metadata has `title`, `description`, `features`, `store`, and `categories`; it has no top-level `brand`. Categories are empty lists on every product, so the default config selects `title`, `description`, `features`, and `store`. Catalog ratings, rating counts, and review text are not content inputs.

Text cleanup strips outer whitespace, recursively joins list-valued strings, and ignores nulls, blank strings, and literal `None`, `null`, or `nan` strings. No replacement text is invented. TF-IDF lowercases, removes English stop words, uses unigrams and bigrams, requires document frequency of at least 2, caps the vocabulary at 200,000 terms, and L2-normalizes vectors. The configured top-N default is 5. Products with no usable vector return no similar items. Unknown parent IDs raise `KeyError`.

The fitted matrix remains CSR sparse. Each query computes the selected source row against the sparse catalog matrix; the code never constructs a dense all-pairs matrix. Storage scales with nonzero TF-IDF values, while a query still has to compare the source with the catalog. Results omit zero-similarity items and break score ties by `parent_asin`.

```python
from nexarecommend.recommenders.content_based import ContentBasedRecommender
import pandas as pd

metadata = pd.read_parquet("data/processed/metadata.parquet")
model = ContentBasedRecommender.from_config("configs/content_based.json").fit(metadata)
similar = model.recommend_similar("PRODUCT_PARENT_ASIN")
```

Generate the actual-data similarity report, including sparse matrix diagnostics and sample recommendations:

```powershell
python -m nexarecommend.recommenders.content_based_report
```

## Personalized item-based collaborative filtering

`CollaborativeFilteringRecommender` learns item relationships from user `rating` interactions keyed by `user_id` and `parent_asin`. It differs from content similarity: content-based recommendations compare product text, while collaborative filtering compares products by the users who rated them and the ratings they gave. `asin` remains a separate source field and is not substituted for `parent_asin`. Metadata contributes titles only; catalog `average_rating`, `rating_number`, review text, and evaluation data are not model inputs.

The model builds a sparse user-item CSR matrix. Item cosine similarity is computed from rating vectors, then shrunk by `common_users / (common_users + similarity_shrinkage)`. Pairs below `min_common_users` are removed, and each product retains at most `max_neighbors` positive neighbours. For a user, candidate scores are similarity-weighted means of that user's ratings:

```text
score(user, candidate) = sum(similarity(rated_item, candidate) * user_rating)
                         / sum(similarity(rated_item, candidate))
```

Already-rated products are excluded. Null user IDs, product IDs, and ratings are excluded and counted; invalid non-null ratings are rejected. Duplicate user-product ratings are combined using the configured `mean` policy by default. Missing metadata does not remove an interacted product; its recommendation title is null. Unknown users and users without usable history receive clear errors.

`configs/collaborative.json` controls the input paths and output report paths. Model settings mean:

- `duplicate_policy`: combine repeated user-product ratings by `mean` (default) or `median`.
- `max_neighbors`: cap retained similar products per item.
- `min_common_users`: require at least this many users to have rated both items.
- `similarity_shrinkage`: reduce cosine scores when the co-rating count is small.
- `top_n`: default recommendation count.
- `min_user_history`: minimum usable ratings required for a request.
- `similarity_block_size`: item rows per product block if preflight selects blockwise computation.

Before similarity construction, fit estimates pair counts and memory. It uses full sparse products when their conservative estimate is below 256 MiB; otherwise it multiplies in sparse item-row blocks. It never creates a dense user-item or dense item-item matrix. The neighbor graph is stored as sparse CSR.

```python
import pandas as pd
from nexarecommend.recommenders.collaborative import CollaborativeFilteringRecommender

reviews = pd.read_parquet("data/processed/reviews.parquet")
metadata = pd.read_parquet("data/processed/metadata.parquet")
model = CollaborativeFilteringRecommender.from_config("configs/collaborative.json")
model.fit(reviews, metadata)
recommendations = model.recommend_for_user("USER_ID", n=10)
```

Generate interaction, sparse-memory, similarity, and sample recommendation reports (sample user IDs are omitted):

```powershell
python -m nexarecommend.recommenders.collaborative_report
```

This is a personalized model for users with known interactions. It has no user cold-start solution. Its ranking performance is evaluated in the offline evaluation pipeline; see `reports/evaluation_report.md` for measured results and limitations. Catalog products without observed user interactions cannot acquire collaborative evidence.

## TruncatedSVD matrix factorization

`SVDRecommender` factorizes the sparse user-item rating matrix with scikit-learn `TruncatedSVD`. Its uncentered decomposition learns user and product latent factors and reconstructs an estimated rating with their dot product. By default, a scalar output offset calibrates the average reconstruction on observed training entries to the observed training rating mean. This offset is applied after factorization and does not center the matrix supplied to `TruncatedSVD`. This differs from item-based collaborative filtering, which builds explicit item-neighbour similarities from co-ratings. It also differs from conventional centered SVD, which typically subtracts a mean before decomposition; scikit-learn `TruncatedSVD` does not center the input, and it is not Surprise's SVD algorithm.

`configs/svd.json` uses 32 components, randomized seed 42, five power iterations, mean duplicate aggregation, top 10 recommendations, and clips predictions to [1, 5]. Thirty-two components are a moderate rank relative to the actual matrix dimensions, while keeping dense user factors manageable. The default minimum is one interaction for users and products so sparse catalog coverage is retained; a one-rating user factor remains weakly informed. Raise these minimums to trade coverage for interaction support.

Null user IDs, product IDs, and ratings are excluded and counted. Invalid non-null ratings are rejected. Repeated user-product ratings are combined by configurable mean (default) or median. `parent_asin` identifies products; `asin` stays separate. Metadata supplies titles only, and products missing metadata remain in recommendations with null titles. New users and products without observed interactions have no factors or fallback predictions. Predictions are clipped to [1, 5] by default; set `clip_predictions` to false to receive the raw reconstruction.

The ratings matrix stays CSR sparse during factorization. The user latent-factor array and product factor matrix are dense but are much smaller than the user-item matrix. `recommend` reconstructs one user's product score vector at a time, excludes already-rated products by default, and resolves ties by `parent_asin`. SVD does not solve cold start and users with one rating can have unreliable predictions. Rating-prediction and ranking results are reported in the offline evaluation outputs. Rating metrics apply only to supported user-product pairs; see `reports/evaluation_report.md` for results and limitations.

```python
import pandas as pd
from nexarecommend.recommenders.svd import SVDRecommender

reviews = pd.read_parquet("data/processed/reviews.parquet")
metadata = pd.read_parquet("data/processed/metadata.parquet")
model = SVDRecommender.from_config("configs/svd.json").fit(reviews, metadata)
predicted_rating = model.predict_rating("USER_ID", "PRODUCT_PARENT_ASIN")
recommendations = model.recommend("USER_ID", n=10, exclude_rated=True)
```

Generate the reproducible SVD diagnostics and examples for users with different history sizes (sample user IDs are omitted):

```powershell
python -m nexarecommend.recommenders.svd_report
```

## Hybrid recommendation engine

`HybridRecommender` composes the existing popularity, content, item-based collaborative, and SVD recommenders. It does not reproduce their algorithms. Pass existing model objects or load the established model configs through `HybridRecommender.from_config("configs/hybrid.json")`. `fit(reviews, metadata)` fits only components that are not already fitted and records component fit errors rather than stopping other models.

Initial weights are popularity 0.15, content 0.25, collaborative 0.30, and SVD 0.30. These sum to 1 and are engineering defaults, not evaluation-tuned values. Each component's returned candidate scores are min-max normalized within that candidate list. A constant list maps to 0.5; non-finite scores are excluded and counted. For each product, the hybrid score is the weighted sum of component scores that are available; missing scores are omitted, not imputed. A product from only one model therefore keeps only that model's configured weight. Candidate-list min-max values depend on the request and candidate limits, so they are not calibrated probabilities.

Content similarity is max-aggregated across up to `content_sources_per_user` distinct products from the user's observed history. Candidate limits bound generation per component (and per content source). Already-rated products are excluded by default. If no personalized model returns candidates, popularity candidates can be returned with `contributing_models=["popularity_fallback"]`; this is explicitly labeled and is not presented as a personalized model prediction. Missing titles remain null.

```python
import pandas as pd
from nexarecommend.recommenders.hybrid import HybridRecommender

reviews = pd.read_parquet("data/processed/reviews.parquet")
metadata = pd.read_parquet("data/processed/metadata.parquet")
model = HybridRecommender.from_config("configs/hybrid.json").fit(reviews, metadata)
recommendations = model.recommend("USER_ID", n=10, exclude_rated=True)
diagnostics = model.last_recommendation_diagnostics_
```

Generate sample outputs and component availability diagnostics from the processed data:

```powershell
python -m nexarecommend.recommenders.hybrid_report
```

Hybrid performance is measured through the chronological offline evaluation pipeline and compared with individual recommenders. Results are documented in `reports/evaluation_report.md`. Interpret these results in the context of the 500-user validation/test samples and limited availability of relevant recommendation candidates.

## Environment setup

Python 3.12 is the supported runtime.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install -e .
```

Run the test suite with:

```powershell
python -m pytest
```

## Dataset

Place the Amazon Reviews 2023 All_Beauty review and metadata parquet files under `data/raw/`. Raw and processed datasets are intentionally excluded from version control. The existing dataset verification notebook is `notebooks/00_dataset_verification.ipynb`.

### Dataset attribution

This project uses the **Amazon Reviews 2023** dataset, collected by McAuley Lab. The selected category is `All_Beauty`.

- Official dataset website: https://amazon-reviews-2023.github.io/
- Dataset repository: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

Please refer to the original dataset source for its usage terms and attribution requirements.

**Research paper:**

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.

## Inspect and preprocess the dataset

From the repository root, after installing the package (or with `src` on `PYTHONPATH`), run:

```powershell
python -m nexarecommend.data.inspect_dataset
python -m nexarecommend.data.preprocess_dataset
```

The inspection command reads the two configured raw parquet files and writes deterministic JSON and Markdown reports under `reports/`. It records schemas, nulls, blank strings, empty lists, literal `None` strings, key counts, ratings, timestamp bounds, and `parent_asin` relationship coverage. Reports include source file sizes and SHA-256 digests.

The preprocessing command reads `configs/preprocessing.json`, writes separate review and metadata parquet files under `data/processed/`, and writes a report under `reports/`. It preserves all rows and both product identifiers, validates the many-to-one left join by `parent_asin`, retains metadata products without reviews, converts only the exact metadata price string `None` to null, and adds UTC `review_datetime` from the original millisecond timestamp while retaining that timestamp. Empty `categories` lists are preserved as empty lists. Neither command modifies raw data.

Run the synthetic test suite without pytest using Python's standard library:

```powershell
python -m unittest discover -s tests -v
```

## Offline evaluation

Run `python -m nexarecommend.evaluation.runner --config configs/evaluation.json` to regenerate the JSON and Markdown reports, metrics CSV, and effective configuration under `reports/`. The evaluator aggregates duplicate user-product pairs before a per-user chronological split, with rating means and maximum pair timestamps. Tied timestamps use ascending `parent_asin`. Users with fewer than three distinct pairs are excluded because they cannot populate train, validation, and test. This makes actual global partition sizes differ from the requested 80/10/10 when user histories are short.

All review-trained models and hybrid components are fit on train only. Candidate hybrid weights are selected by validation NDCG@10; the test partition is used for baseline and selected-weight results only. Ranking relevance is rating >= 4; users with no relevant held-out products are counted and omitted from macro ranking averages. Precision divides by K; MAP@K divides by min(relevant test products, K); catalog coverage uses unique recommended products divided by full metadata catalog size. The configured deterministic sample cap is 500 users per partition, so report metrics are measured on that sample rather than all eligible users. Full metadata is used as item-side content available at recommendation time; no held-out ratings enter content features.

## FastAPI recommendation service

The API loads the processed review and metadata Parquet files once in the FastAPI lifespan, fits the five existing recommenders once, and reuses them for requests. Model fitting does not run during module import. If startup fitting fails, `/health` reports degraded readiness and recommendation routes return HTTP 503; the detailed exception remains in server logs.

Start the server from the repository root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\src"
python -m uvicorn nexarecommend.api.main:app --host 127.0.0.1 --port 8000
```

The service reads `data/processed/reviews.parquet`, `data/processed/metadata.parquet`, and the existing recommender JSON configs. Override paths with `NEXARECOMM_PROJECT_ROOT`, `NEXARECOMM_REVIEWS_PATH`, `NEXARECOMM_METADATA_PATH`, `NEXARECOMM_POPULARITY_CONFIG`, `NEXARECOMM_CONTENT_CONFIG`, `NEXARECOMM_COLLABORATIVE_CONFIG`, `NEXARECOMM_SVD_CONFIG`, and `NEXARECOMM_HYBRID_CONFIG`. Relative paths resolve from the configured project root; absolute Windows paths are supported.

Available endpoints:

- `GET /health`
- `GET /recommendations/popular?limit=10`
- `GET /recommendations/similar/{parent_asin}?limit=10`
- `GET /recommendations/users/{user_id}?limit=10`
- `GET /ratings/predict?user_id=...&parent_asin=...`

Interactive Swagger UI is at `http://127.0.0.1:8000/docs`; ReDoc is at `/redoc` and the OpenAPI document is at `/openapi.json`. Recommendation endpoint tests use mocked recommenders to avoid retraining the full dataset.

## Streamlit recommendation dashboard

The Streamlit frontend lives under `app/` and uses the FastAPI HTTP API for all recommendations and predictions. It does not load processed datasets or fit models. The API base URL defaults to `http://127.0.0.1:8000`; set `NEXARECOMM_API_URL` before starting Streamlit to use another backend. The reusable HTTP client applies a request timeout, validates response fields, and reports connection, HTTP, and malformed-response errors in the UI.

Start FastAPI in the first PowerShell terminal and wait until model loading completes:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\src"
python -m uvicorn nexarecommend.api.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit from the repository root in a second terminal:

```powershell
.\.venv\Scripts\Activate.ps1
$env:NEXARECOMM_API_URL = "http://127.0.0.1:8000"
python -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). The dashboard links to popular products, similar products, personalized hybrid recommendations, and SVD rating prediction. Empty recommendation lists are shown as empty results, and user or product IDs must be supplied where requested. A predicted rating is labeled as a model estimate, not a customer review.

## Docker Compose deployment

Docker requires Docker Desktop with its Linux container engine available and Docker Compose v2 (`docker compose`). The Compose stack builds separate Python 3.12 backend and frontend images. Processed data stays on the host and is bind-mounted read-only into the backend; it is not copied into either image.

The default host data directory is `./data/processed` and must contain these exact files:

```text
data/processed/
├── reviews.parquet
└── metadata.parquet
```

If the files are stored elsewhere, set `NEXARECOMM_DATA_DIR` to that directory before running Compose. On Windows, use a path with forward slashes, for example `C:/datasets/NexaRecommend/processed`. The backend mounts this directory at `/app/data/processed`; its configured paths remain `/app/data/processed/reviews.parquet` and `/app/data/processed/metadata.parquet`. Existing API config override variables are set to the config files copied into the backend image. The frontend uses `NEXARECOMM_API_URL=http://backend:8000` on the Compose network.

Build and start both services from the repository root:

```powershell
docker compose build
docker compose up -d
```

Check service health and logs:

```powershell
docker compose ps
docker compose logs -f backend frontend
```

Stop the stack with:

```powershell
docker compose down
```

By default, the host API is at `http://127.0.0.1:8000`, Swagger UI is at `http://127.0.0.1:8000/docs`, and Streamlit is at `http://localhost:8501`. If either host port is already in use, override `NEXARECOMM_BACKEND_PORT` or `NEXARECOMM_FRONTEND_PORT` before `docker compose up`; container ports stay 8000 and 8501, and the frontend continues to call `http://backend:8000`. The frontend waits for the backend health check, which requires `models_loaded=true`, before starting. A local full-data startup took approximately 134 seconds; container startup time depends on the host and is not guaranteed to match. The health check allows five minutes for initial model loading.

If the backend remains unhealthy, confirm that both Parquet files exist inside the configured host directory and inspect `docker compose logs -f backend`. A “bind source path does not exist” message means `NEXARECOMM_DATA_DIR` is incorrect. If a port is already in use, stop the other process or change the host side of the port mapping in `docker-compose.yml`. The frontend will not start until the backend is healthy.

## Dataset versioning with DVC

DVC tracks the two configured raw Parquet sources with pointer files under `data/raw/`. The processed Parquet outputs are outputs of the DVC preprocessing stage. Raw and processed Parquet files remain outside Git; the DVC pointer files, `dvc.yaml`, `dvc.lock`, and `.dvc/config` belong in Git. The default remote is a local directory at `.dvc-storage/`, ignored by Git. This keeps dataset content on the current machine and does not upload it to a public service.

This workspace's DVC metadata uses `core.no_scm=true` because DVC initialization in SCM mode was denied write access to the existing `.git/objects` directory. DVC commands and pipeline stages work in this mode; Git tracking of the DVC metadata is performed explicitly with the Git commands below. `core.site_cache_dir` is set to `.dvc-site-cache/` so DVC state stays inside the project rather than using a machine-wide protected cache location.

The source files expected by the existing configs are:

```text
data/raw/raw_review_All_Beauty/full-00000-of-00001.parquet
data/raw/raw_meta_All_Beauty/full-00000-of-00001.parquet
```

After activating `.venv`, run DVC with the source package available:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\src"
dvc status
dvc dag
dvc repro
dvc push
```

`dvc repro` runs inspection, preprocessing, and processed-output validation in dependency order. It does not fit recommendation models or touch the evaluation reports. Inspection and preprocessing reports remain ordinary Git-tracked reports and are declared as non-cached outputs; processed Parquet output is stored in the DVC cache. `reports/processed_validation.json` summarizes processed row counts, product-key uniqueness, and review-to-metadata join cardinality. A full evaluation remains a separate command.

To use a shared private remote later, configure it explicitly rather than pointing the project at a public location. For example, replace the default local remote with a private S3 or SSH endpoint using `dvc remote modify --local local url <private-remote-url>` (or add a named remote with `dvc remote add --local <name> <private-remote-url>`). Keep credentials in the DVC local config or the provider's credential environment; do not commit credentials. `dvc push` and `dvc pull` transfer dataset objects to and from the selected remote. The checked-in `.dvc/config` currently selects the workspace-local remote only.

## Evaluation tracking with MLflow

MLflow is a development dependency in `requirements-dev.txt`; it is not installed into the API or Streamlit Docker images. The evaluation runner can log the report it just generated as separate `hybrid-baseline-new-evaluation` and `hybrid-tuned-new-evaluation` runs:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "$PWD\src"
python -m nexarecommend.evaluation.runner --config configs/evaluation.json --mlflow
```

That command runs the established evaluation and writes its configured report files before logging. It may replace the existing evaluation report files, so run it when a new evaluation is intended. To register the current checked-in evaluation outputs without fitting models or regenerating reports, use the historical import command:

```powershell
python -m nexarecommend.evaluation.mlflow_tracking --import-existing --config configs/evaluation.json
```

Historical imports carry the `experiment.origin=historical_import` tag and identify their runs as historical. Runs record configuration values, dataset SHA-256 identities from the report, split settings, random seed, recommender configurations, hybrid weights, ranking metrics, catalog coverage, and rating MAE/RMSE when present. Baseline and validation-selected hybrid results are separate runs. Test metrics are logged as outcomes; the test partition is never used for weight selection. Evaluation JSON, Markdown, CSV, and effective config files are logged under the MLflow `evaluation/` artifact directory. Raw and processed datasets are never logged as artifacts.

The local tracking store defaults to `./mlruns`. To change it, set `MLFLOW_TRACKING_URI`; to choose the experiment set `NEXARECOMM_MLFLOW_EXPERIMENT`. `NEXARECOMM_MLFLOW_ARTIFACT_ROOT` can set the artifact location when the experiment is first created. Start the local UI with:

```powershell
python -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` to compare runs. Filter by `experiment.origin` to separate imported historical results from newly executed evaluations, then compare the baseline and tuned runs within each origin. Metrics are measured results from the evaluation report; no run is created by unit tests.

## Git and DVC workflow

Add DVC metadata and source pointers to Git while leaving Parquet content ignored:

```powershell
git add .gitignore .dvc/config .dvc/.gitignore .dvcignore dvc.yaml dvc.lock data/raw/raw_review_All_Beauty/full-00000-of-00001.parquet.dvc data/raw/raw_meta_All_Beauty/full-00000-of-00001.parquet.dvc
git commit -m "Track dataset pipeline with DVC"
dvc push
```

If `dvc repro` changes code/config dependencies, review and add the resulting `dvc.lock` update with the relevant code/config changes. Keep `.dvc-storage/`, `.dvc/cache/`, and Parquet files out of Git. MLflow's local `mlruns/` directory is also ignored; use a deliberate shared MLflow tracking/artifact service before collaborating across machines.

## Development roadmap

1. Project architecture and environment (complete)
2. Dataset inspection, EDA, and preprocessing (complete)
3. Popularity recommendations (complete)
4. Content-based recommendations (complete)
5. Collaborative filtering (complete)
6. SVD matrix factorization (complete)
7. Hybrid recommendations (complete)
8. Model evaluation and comparison (complete)
9. FastAPI backend (complete)
10. Streamlit frontend (complete)
11. Docker deployment (complete)
12. MLflow and DVC integration (complete)
13. Testing, documentation, and GitHub preparation
