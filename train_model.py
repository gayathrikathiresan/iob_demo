import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import networkx as nx
from sklearn.utils.class_weight import compute_sample_weight

# Load graph and patterns
with open('transaction_graph.pkl', 'rb') as f:
    G = pickle.load(f)

patterns_df = pd.read_csv('graph_patterns.csv')
legit_df = pd.read_csv('legitimate_transactions.csv')
illegit_df = pd.read_csv('illegitimate_transactions.csv')
transactions_df = pd.concat([legit_df, illegit_df], ignore_index=True)

# Get actual mule accounts from patterns
mule_accounts_from_patterns = set()
for _, row in patterns_df.iterrows():
    mule_accounts_from_patterns.add(row['account_number'])
    connected = row['connected_accounts'].split('|')
    mule_accounts_from_patterns.update(connected)

print(f"Mule accounts from patterns: {len(mule_accounts_from_patterns)}")

# Re-label with pattern data
for node in G.nodes():
    G.nodes[node]['is_mule'] = 1 if node in mule_accounts_from_patterns else 0

# Enhanced Features
features = []
labels = []
node_ids = []

for node in G.nodes():
    node_ids.append(node)
    
    # Network metrics
    in_deg = G.in_degree(node)
    out_deg = G.out_degree(node)
    total_deg = in_deg + out_deg
    
    # Transaction characteristics
    outgoing_txs = transactions_df[transactions_df['sender_account_id'] == node]
    incoming_txs = transactions_df[transactions_df['receiver_account_id'] == node]
    
    avg_outgoing = outgoing_txs['amount'].mean() if len(outgoing_txs) > 0 else 0
    avg_incoming = incoming_txs['amount'].mean() if len(incoming_txs) > 0 else 0
    std_outgoing = outgoing_txs['amount'].std() if len(outgoing_txs) > 0 else 0
    std_incoming = incoming_txs['amount'].std() if len(incoming_txs) > 0 else 0
    
    # Transaction frequency ratio
    txn_frequency = (len(outgoing_txs) + len(incoming_txs)) / max(1, total_deg)
    
    # Account type
    account_type = G.nodes[node]['account_type']
    type_savings = 1 if account_type == 'savings' else 0
    
    # Pattern indicators
    high_in_degree = 1 if in_deg > 20 else 0
    high_out_degree = 1 if out_deg > 20 else 0
    high_variance = 1 if (std_outgoing > avg_outgoing * 0.5 or std_incoming > avg_incoming * 0.5) else 0
    
    feature_vector = [
        in_deg,
        out_deg,
        total_deg,
        avg_outgoing if not np.isnan(avg_outgoing) else 0,
        avg_incoming if not np.isnan(avg_incoming) else 0,
        std_outgoing if not np.isnan(std_outgoing) else 0,
        std_incoming if not np.isnan(std_incoming) else 0,
        type_savings,
        txn_frequency,
        high_in_degree,
        high_out_degree,
        high_variance,
        len(outgoing_txs),
        len(incoming_txs)
    ]
    
    features.append(feature_vector)
    labels.append(G.nodes[node]['is_mule'])

features = np.array(features)
labels = np.array(labels)

print(f"\nDataset Statistics:")
print(f"Total samples: {len(features)}")
print(f"Mule accounts: {sum(labels)}")
print(f"Legitimate accounts: {len(labels) - sum(labels)}")
print(f"Class ratio: {sum(labels)/len(labels):.2%} mule, {(len(labels)-sum(labels))/len(labels):.2%} legitimate")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42, stratify=labels)

# Compute sample weights for class imbalance
sample_weights = compute_sample_weight('balanced', y_train)

# Gradient Boosting with better handling of imbalance
model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8,
    min_samples_split=5,
    min_samples_leaf=2,
    subsample=0.8,
    random_state=42,
    verbose=0
)
model.fit(X_train, y_train, sample_weight=sample_weights)

# Predictions
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("\n" + "="*60)
print("MODEL PERFORMANCE (Gradient Boosting)")
print("="*60)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
try:
    print(f'ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}')
except:
    print('ROC-AUC: N/A')
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Mule']))
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"True Negatives: {cm[0,0]}, False Positives: {cm[0,1]}")
print(f"False Negatives: {cm[1,0]}, True Positives: {cm[1,1]}")

# Feature importance
feature_names = ['In-Degree', 'Out-Degree', 'Total-Degree', 'Avg-Out-Amt', 'Avg-In-Amt', 
                 'Std-Out-Amt', 'Std-In-Amt', 'Type-Savings', 'Txn-Frequency',
                 'High-In-Deg', 'High-Out-Deg', 'High-Variance', 'Out-Txns', 'In-Txns']
importances = model.feature_importances_
print("\nTop 7 Important Features:")
for idx in np.argsort(importances)[-7:][::-1]:
    print(f"  {feature_names[idx]}: {importances[idx]:.4f}")

# Save model
import joblib
joblib.dump(model, 'rf_model.pkl')
joblib.dump({'feature_names': feature_names, 'classes': ['Legitimate', 'Mule']}, 'model_meta.pkl')
print("\nModel saved to rf_model.pkl")