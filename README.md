# Mule Account Detection for IOB Bank Hackathon

This project builds a graph from bank transaction data and trains a machine learning model to detect mule accounts (accounts used in money laundering).

## Dataset
- `accounts.csv`: Account details
- `legitimate_transactions.csv`: Legit transactions
- `illegitimate_transactions.csv`: Suspicious transactions
- `graph_patterns.csv`: Detected suspicious patterns

## Graph Construction
- Nodes: Accounts
- Edges: Transactions (directed from sender to receiver)
- Labels: Mule accounts from patterns

## Model
- Features: In-degree, out-degree, account type
- Classifier: Random Forest
- Accuracy: ~99%, but low recall for mules due to imbalance

## Frontend
- Streamlit app for account analysis and subgraph visualization

## Usage
1. Run `python data_processing.py` to build graph
2. Run `python train_model.py` to train model
3. Run `streamlit run app.py` to launch frontend

## Hosting
### Streamlit Community Cloud
1. Push this repository to GitHub.
2. Go to https://share.streamlit.io and sign in.
3. Create a new app and connect your GitHub repository.
4. Set the app file path to `app.py`.

### Render / Heroku
- Use the existing `Procfile` and `requirements.txt`.
- Set the start command to:
  `streamlit run app.py --server.port $PORT --server.enableCORS false`

## Requirements
- Python 3.8+
- pandas, networkx, scikit-learn, streamlit, plotly