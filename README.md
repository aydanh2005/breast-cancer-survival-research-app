# Five-Year Relapse-Free Outcome Research Demonstrator

This repository accompanies Aydan Huseynli’s bachelor’s thesis on five-year relapse-free survival prediction using retrospective METABRIC clinical data. It includes the Streamlit research demonstrator, analysis scripts, and saved internal validation outputs.

[**Open the live Streamlit demonstrator**](https://breast-cancer-survival-research.streamlit.app/) · [**View the thesis release v1.0-thesis**](https://github.com/aydanh2005/breast-cancer-survival-research-app/releases/tag/v1.0-thesis) (`c677c2f`)

**Academic demonstration only.** The application has not been clinically validated and must not be used for diagnosis, treatment, referral, or follow-up decisions.

![Streamlit prediction screen showing illustrative event risk and event-free probability](docs/screenshots/prediction.png)

## Explore the demonstrator

Enter eight baseline clinicopathological predictors to view illustrative event risk and event-free probability at 59.9 months. The **Prediction** tab compares the three models’ risk estimates for the same example profile.

![Predicted event risk estimates from the three models](docs/screenshots/model-comparison.png)

<details>
<summary>View the eight baseline input fields</summary>

<img src="docs/screenshots/clinical-inputs.png" alt="Streamlit form with eight baseline clinical input fields" width="380">

</details>

The **Explanation** tab displays global SHAP importance from the validation refits.

![Validation-based global SHAP feature importance](docs/screenshots/global-shap.png)

## Internal validation and deployment

The thesis compared an NPI-based Cox reference model, multivariable Cox regression, and a Random Survival Forest using three repetitions of stratified five-fold cross-validation. Time-specific metrics were evaluated at 59.9 months. A paired patient-level bootstrap was used to estimate uncertainty in concordance differences.

The live app generates illustrative predictions using deployment models fitted separately on the full eligible cohort. The deployed Random Survival Forest uses 60 trees and a maximum depth of 10. Performance estimates reported in the thesis come from repeated out-of-fold validation.

## Repository contents

| Path | Contents |
| --- | --- |
| [app.py](app.py) | Streamlit application |
| [src/run_repeated_validation.py](src/run_repeated_validation.py) | Repeated internal validation script |
| [src/train_deployment_models.py](src/train_deployment_models.py) | Deployment model training script |
| [outputs/](outputs/) | Saved predictions, concordance comparisons, calibration summaries, and global SHAP importance |
| [data/processed/](data/processed/) | Processed METABRIC analysis cohort |

## Data licensing and attribution

See [DATA_LICENSE.md](DATA_LICENSE.md) for the processed cohort’s source, redistribution terms, and attribution to cBioPortal and the original METABRIC publications.
## Limitations

- The models were developed and internally validated using a single retrospective METABRIC cohort. Performance in independent or contemporary populations remains unknown.
- Missing predictors were imputed within training folds. The findings depend on the recorded clinicopathological variables and the source-defined relapse-free survival endpoint.
- The paired bootstrap intervals were based on fixed out-of-fold predictions and do not capture variability from refitting the models.
- Global SHAP rankings describe patterns in the RSF predictions. They do not establish causal effects.
