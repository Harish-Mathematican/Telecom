# Which customers will leave?

[![Tests](https://github.com/Harish-Mathematican/Telecom/actions/workflows/tests.yml/badge.svg)](https://github.com/Harish-Mathematican/Telecom/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harish-Mathematican/Telecom/blob/main/source-code/telecom_churn_prediction.ipynb)

A phone company wants to know which customers may leave, so it can talk to them first. This project trains three models on 7,043 customers and shows honestly how well they work.

## Results

Scores are for 1,409 customers the models never saw in training.

| Model | Accuracy | Precision | Recall | ROC AUC |
|---|---|---|---|---|
| Always say "stays" | 73.5% | 0% | 0% | 0.500 |
| **Logistic regression** (used in the app) | 73.8% | 50.4% | **78.3%** | 0.842 |
| Random forest | 75.2% | 52.3% | 75.1% | 0.838 |
| Gradient boosting | 80.3% | 66.6% | 51.6% | 0.843 |

- **Recall:** of the customers who leave, how many the model finds.
- **Precision:** of the customers it flags, how many really leave.

Logistic regression finds about 8 in 10 customers who leave. The cost is false alarms: about half of the people it flags would have stayed.

Customers on a month-to-month contract leave most often: 43%, compared with 3% on a two-year contract. That is a link, not proof of a cause.

## Run it on Linux

```bash
git clone https://github.com/Harish-Mathematican/Telecom.git
cd Telecom
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 churn.py            # prints the table above
streamlit run app.py        # opens the app at http://localhost:8501
```

On Ubuntu, if the `venv` line fails, run `sudo apt install python3-venv` first. macOS uses the same commands. On Windows, use `python` and `.venv\Scripts\activate`.

## Files

| File | What it is |
|---|---|
| `churn.py` | Loads the data, trains the models and measures them |
| `app.py` | Shows the trained model's score for one customer |
| `source-code/telecom_churn_prediction.ipynb` | The analysis, step by step |
| `tests/` | Checks the data and that the scores are believable |

## Data

[Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), a sample dataset published by IBM under the Apache 2.0 license. The company is not real.

An earlier version of this project used a different, generated file, and its published scores did not match that file. The data, the code and the scores were replaced together.

## License

[MIT](LICENSE) for the code.
