import pandas as pd

# Load all data
accounts_df = pd.read_csv('accounts.csv')
legit_df = pd.read_csv('legitimate_transactions.csv')
illegit_df = pd.read_csv('illegitimate_transactions.csv')
patterns_df = pd.read_csv('graph_patterns.csv')

# Check all account IDs from transactions
all_sender_accounts = set(legit_df['sender_account_id'].unique()) | set(illegit_df['sender_account_id'].unique())
all_receiver_accounts = set(legit_df['receiver_account_id'].unique()) | set(illegit_df['receiver_account_id'].unique())
all_tx_accounts = all_sender_accounts | all_receiver_accounts

accounts_in_table = set(accounts_df['account_id'].unique())

missing_accounts = all_tx_accounts - accounts_in_table

print(f"Total accounts in accounts.csv: {len(accounts_in_table)}")
print(f"Total accounts in transactions: {len(all_tx_accounts)}")
print(f"Missing accounts: {len(missing_accounts)}")
print(f"Sample missing accounts: {list(missing_accounts)[:10]}")

# Check illegitimate accounts specifically
illegit_senders = set(illegit_df['sender_account_id'].unique())
missing_illegit = illegit_senders - accounts_in_table
print(f"\nMissing illegitimate senders: {len(missing_illegit)}")
print(f"Sample missing illegitimate accounts: {list(missing_illegit)[:10]}")
