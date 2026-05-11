import pandas as pd
import networkx as nx
import pickle

# Load data
accounts_df = pd.read_csv('accounts.csv')
legit_df = pd.read_csv('legitimate_transactions.csv')
illegit_df = pd.read_csv('illegitimate_transactions.csv')
patterns_df = pd.read_csv('graph_patterns.csv')

# Combine transactions
transactions_df = pd.concat([legit_df, illegit_df], ignore_index=True)

# Create graph
G = nx.DiGraph()

# Add nodes
for _, row in accounts_df.iterrows():
    G.add_node(row['account_id'], **row.to_dict())

# Add edges
for _, row in transactions_df.iterrows():
    sender = row['sender_account_id']
    receiver = row['receiver_account_id']
    if sender in G and receiver in G:
        G.add_edge(sender, receiver, **row.to_dict())

# Labels: mule accounts from patterns
mule_accounts = set()
for _, row in patterns_df.iterrows():
    connected = row['connected_accounts'].split('|')
    mule_accounts.update(connected)

# Add label to nodes
for node in G.nodes():
    G.nodes[node]['is_mule'] = 1 if node in mule_accounts else 0

# Save graph
with open('transaction_graph.pkl', 'wb') as f:
    pickle.dump(G, f)

print(f"Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
print(f"Mule accounts: {sum(nx.get_node_attributes(G, 'is_mule').values())}")