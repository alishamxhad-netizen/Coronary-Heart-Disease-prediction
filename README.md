# CHD prediction — corrected notebook + Streamlit app

## Files
| File | Purpose |
|---|---|
| `chd_prediction_corrected.ipynb` | Full corrected pipeline (already executed, outputs included) |
| `app.py` | Streamlit risk estimator |
| `chd_model.joblib` | Trained model + thresholds produced by the notebook (section 10) |
| `model_comparison.csv` | Model comparison table shown in the app |
| `framingham.csv` | Dataset (the notebook reads it from the same folder) |
| `requirements.txt`, `.streamlit/config.toml` | Dependencies and theme |

## Run
```bash
pip install -r requirements.txt jupyter
jupyter notebook chd_prediction_corrected.ipynb   # re-run to regenerate chd_model.joblib (optional)
streamlit run app.py
```
Use scikit-learn >= 1.9 (the model file was pickled with 1.9.1); if you retrain with another version, re-run the notebook so the `.joblib` matches.

## Results (from the saved run)
* Final model: Logistic Regression, CV ROC-AUC 0.739 (tied with linear SVM 0.738)
* Test ROC-AUC 0.698 (95 % CI 0.63–0.75)
* High-sensitivity threshold (risk >= 9.6 %): recall 0.78, precision 0.21
* Balanced threshold (risk >= 18.2 %): fewer false alarms, about half of cases found

Educational use only. Not a medical device.
