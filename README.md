# Five-Year Relapse-Free Outcome Research Demonstrator

This repository accompanies Aydan Huseynli's bachelor's thesis on five-year relapse-free outcome prediction using retrospective METABRIC clinical data. It contains analysis scripts, saved validation outputs, and a Streamlit research demonstrator.

- [Thesis release v1.0-thesis (commit c677c2f)](https://github.com/aydanh2005/breast-cancer-survival-research-app/releases/tag/v1.0-thesis)
- [Live Streamlit demonstrator](https://breast-cancer-survival-research.streamlit.app/)

## Study and demonstrator

The study compared an NPI-based Cox reference model, multivariable Cox regression, and a Random Survival Forest using three repetitions of stratified five-fold cross-validation. Time-specific metrics were evaluated at 59.9 months. A paired patient-level bootstrap was used to estimate uncertainty in concordance differences.

The Streamlit app generates illustrative predictions using deployment models fitted separately on the full eligible cohort. The deployment Random Survival Forest uses 60 trees and a maximum depth of 10. The app also displays stored performance results and global SHAP importance from repeated internal validation.

**Academic demonstration only.** The app has not been clinically validated and must not be used for diagnosis, treatment, referral, or follow-up decisions.

## Repository contents

| Path | Contents |
| --- | --- |
| [app.py](app.py) | Streamlit application |
| [src/run_repeated_validation.py](src/run_repeated_validation.py) | Repeated internal validation script |
| [src/train_deployment_models.py](src/train_deployment_models.py) | Deployment model training script |
| [outputs/](outputs/) | Saved out-of-fold predictions, concordance comparisons, calibration summaries, and global SHAP importance |
| [data/processed/](data/processed/) | Processed METABRIC analysis cohort |

## Run locally

From the repository root, using Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). To regenerate the deployment model bundle, run `python src/train_deployment_models.py` from the repository root. The deployment random seed is 2026.

## Data licensing and attribution

See [DATA_LICENSE.md](DATA_LICENSE.md) for the processed cohort's source, redistribution terms, and attribution to cBioPortal and the original METABRIC publications.
