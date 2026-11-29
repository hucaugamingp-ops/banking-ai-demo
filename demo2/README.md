# AI-Driven Personalization for Error Prevention: a banking-app prototype

Supporting artefact for BTEC HND Computing, Unit 16 (Computing Research Project).
It is a **web-based prototype that simulates a mobile banking flow**. All accounts, payees and histories are simulated; no real money or personal data is used.

## What it contains
| Tab | Purpose |
|---|---|
| Bank simulator | Simulated account with a personalised Isolation Forest, payee history scan, alerts and hard stop |
| Dataset lab | A real test transaction from the ULB dataset scored by the Random Forest |
| Friction trade-off | Alert threshold vs frauds caught vs genuine payments challenged |
| Model comparison | Random Forest vs Isolation Forest metrics on the ULB test set |

## Run locally
```
pip install -r requirements.txt
python -m streamlit run app.py        # Windows: py -m streamlit run app.py, or double-click run_demo.bat
```

## Files
- `app.py` Streamlit interface; `sim.py` account simulator and scoring logic; `compat.py` workaround for Windows Application Control blocking part of scikit-learn
- `models/` trained models (seed 42); `data/` demo sample and evaluation results
- The full ULB dataset is **not** included: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Limits
Rules and thresholds in the simulator are my own design and are not validated; the account history is generated, so no accuracy is claimed for the simulator. Model results (RQ1) come from one train-test split of a 2013 European dataset.
