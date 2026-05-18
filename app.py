import streamlit as st
import pickle
import joblib
import networkx as nx
import plotly.graph_objects as go
import pandas as pd
import numpy as np

st.set_page_config(layout="wide", page_title="Mule Account Detection")

# Load data
@st.cache_resource
def load_data():
    with open('transaction_graph.pkl', 'rb') as f:
        G = pickle.load(f)
    model = joblib.load('rf_model.pkl')
    return G, model

@st.cache_data
def load_transactions():
    legit_df = pd.read_csv('legitimate_transactions.csv')
    illegit_df = pd.read_csv('illegitimate_transactions.csv')
    return pd.concat([legit_df, illegit_df], ignore_index=True)

@st.cache_data
def get_all_accounts():
    accounts_df = pd.read_csv('accounts.csv')
    return accounts_df

def compute_features(node, G, transactions_df):
    """Compute features for a node"""
    in_deg = G.in_degree(node)
    out_deg = G.out_degree(node)
    total_deg = in_deg + out_deg
    
    outgoing_txs = transactions_df[transactions_df['sender_account_id'] == node]
    incoming_txs = transactions_df[transactions_df['receiver_account_id'] == node]
    
    avg_outgoing = outgoing_txs['amount'].mean() if len(outgoing_txs) > 0 else 0
    avg_incoming = incoming_txs['amount'].mean() if len(incoming_txs) > 0 else 0
    std_outgoing = outgoing_txs['amount'].std() if len(outgoing_txs) > 0 else 0
    std_incoming = incoming_txs['amount'].std() if len(incoming_txs) > 0 else 0
    
    txn_frequency = (len(outgoing_txs) + len(incoming_txs)) / max(1, total_deg)
    
    account_type = G.nodes[node]['account_type']
    type_savings = 1 if account_type == 'savings' else 0
    
    high_in_degree = 1 if in_deg > 20 else 0
    high_out_degree = 1 if out_deg > 20 else 0
    high_variance = 1 if (std_outgoing > avg_outgoing * 0.5 or std_incoming > avg_incoming * 0.5) else 0
    
    feature_vector = [
        in_deg, out_deg, total_deg,
        avg_outgoing if not np.isnan(avg_outgoing) else 0,
        avg_incoming if not np.isnan(avg_incoming) else 0,
        std_outgoing if not np.isnan(std_outgoing) else 0,
        std_incoming if not np.isnan(std_incoming) else 0,
        type_savings, txn_frequency, high_in_degree, high_out_degree, high_variance,
        len(outgoing_txs), len(incoming_txs)
    ]
    
    return {
        'in_degree': in_deg,
        'out_degree': out_deg,
        'total_degree': total_deg,
        'avg_outgoing': avg_outgoing,
        'avg_incoming': avg_incoming,
        'std_outgoing': std_outgoing,
        'std_incoming': std_incoming,
        'high_in_degree': high_in_degree,
        'high_out_degree': high_out_degree,
        'high_variance': high_variance,
        'out_txn_count': len(outgoing_txs),
        'in_txn_count': len(incoming_txs),
        'feature_vector': feature_vector
    }

def hybrid_detection(node, G, transactions_df, model):
    """Hybrid detection: ML + Rule-based"""
    feats = compute_features(node, G, transactions_df)
    
    # ML prediction
    X = np.array([feats['feature_vector']])
    ml_pred = model.predict(X)[0]
    ml_prob = model.predict_proba(X)[0][1]
    
    # Rule-based scoring
    risk_score = 0
    reasons = []
    
    if feats['in_degree'] > 30:
        risk_score += 2
        reasons.append(f"High incoming transactions ({feats['in_degree']})")
    elif feats['in_degree'] > 15:
        risk_score += 1
        
    if feats['out_degree'] > 30:
        risk_score += 2
        reasons.append(f"High outgoing transactions ({feats['out_degree']})")
    elif feats['out_degree'] > 15:
        risk_score += 1
    
    if feats['std_incoming'] > feats['avg_incoming'] * 1.5:
        risk_score += 2
        reasons.append("Highly variable incoming amounts")
    
    if feats['std_outgoing'] > feats['avg_outgoing'] * 1.5:
        risk_score += 2
        reasons.append("Highly variable outgoing amounts")
    
    # Combined decision
    combined_score = (ml_prob * 0.5) + (min(risk_score / 8, 1.0) * 0.5)
    threshold = 0.3
    is_mule_predicted = combined_score > threshold
    
    return {
        'ml_prob': ml_prob,
        'risk_score': risk_score,
        'combined_score': combined_score,
        'is_mule': is_mule_predicted,
        'reasons': reasons,
        'features': feats
    }

# Main app
G, model = load_data()
transactions_df = load_transactions()
accounts_df = get_all_accounts()

st.title(" Mule Account Detection System - IOB Bank")
st.markdown("---")

col1, col2 = st.columns([1, 3])

with col1:
    st.markdown("### <span style='color: blue;'>Account Search</span>", unsafe_allow_html=True)
    
    search_type = st.radio("Search by:", ["Account ID", "Account Holder Name"])
    
    if search_type == "Account ID":
        account_id = st.selectbox("Select Account ID", sorted(G.nodes()))
    else:
        holder_name = st.selectbox("Select Account Holder", sorted(accounts_df['account_holder_name'].unique()))
        matching_accounts = accounts_df[accounts_df['account_holder_name'] == holder_name]
        if len(matching_accounts) > 0:
            account_id = st.selectbox("Select Account", matching_accounts['account_id'].tolist())
        else:
            account_id = None

if account_id and account_id in G:
    node = G.nodes[account_id]
    
    # Get detection results
    detection = hybrid_detection(account_id, G, transactions_df, model)
    
    with col1:
        st.markdown("### <span style='color: blue;'>Account Details</span>", unsafe_allow_html=True)
        st.info(f"**Account ID:** {account_id}")
        st.markdown(f"**<span style='color: green;'>Account Holder</span>**: {node['account_holder_name']}", unsafe_allow_html=True)
        st.markdown(f"**<span style='color: green;'>Account Type</span>**: {node['account_type']}", unsafe_allow_html=True)
        st.markdown(f"**<span style='color: green;'>Branch Code</span>**: {node['branch_code']}", unsafe_allow_html=True)
        
        st.subheader("Network Metrics")
        st.markdown(f"**<span style='color: green;'>Incoming Transactions</span>**: {detection['features']['in_degree']}", unsafe_allow_html=True)
        st.markdown(f"**<span style='color: green;'>Outgoing Transactions</span>**: {detection['features']['out_degree']}", unsafe_allow_html=True)
        
        st.markdown("### <span style='color: blue;'>Detection Result</span>", unsafe_allow_html=True)
        
        # Risk indicator
        if detection['combined_score'] > 0.6:
            st.error(f"HIGH RISK - MULE ACCOUNT DETECTED")
            st.metric("Risk Score", f"{detection['combined_score']:.2%}", delta="CRITICAL")
        elif detection['combined_score'] > 0.4:
            st.warning(f"MEDIUM RISK - SUSPICIOUS ACTIVITY")
            st.metric("Risk Score", f"{detection['combined_score']:.2%}", delta="WARNING")
        else:
            st.success(f"LOW RISK - LEGITIMATE ACCOUNT")
            st.markdown(f"**<span style='color: blue;'>Confidence</span>**: {(1 - detection['combined_score']):.2%}", unsafe_allow_html=True)
        
        st.markdown("### <span style='color: blue;'>Analysis Breakdown</span>", unsafe_allow_html=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**ML Model Confidence:**")
            st.markdown(f"<span style='color: green;'>Mule Probability</span>: {detection['ml_prob']:.2%}", unsafe_allow_html=True)
        with col_b:
            st.write("**Rule-Based Score:**")
            st.markdown(f"<span style='color: green;'>Risk Level</span>: {detection['risk_score']}/8", unsafe_allow_html=True)
        
        if detection['reasons']:
            st.subheader("Risk Indicators")
            for reason in detection['reasons']:
                st.write(f"• {reason}")
        
        st.markdown("### <span style='color: blue;'>Ground Truth</span>", unsafe_allow_html=True)
        is_mule = node['is_mule']
        if is_mule:
            st.warning(f"Labeled as: MULE (from patterns)")
        else:
            st.info(f"Labeled as: LEGITIMATE")

with col2:
    if account_id and account_id in G:
        st.markdown("### <span style='color: blue;'>Transaction Network Graph</span>", unsafe_allow_html=True)
        
        # Get neighbors
        successors = list(G.successors(account_id))[:20]
        predecessors = list(G.predecessors(account_id))[:20]
        neighbors = successors + predecessors + [account_id]
        subgraph = G.subgraph(neighbors)
        
        # Layout
        pos = nx.spring_layout(subgraph, k=2, iterations=50, seed=42)
        
        # Edges
        edge_x, edge_y = [], []
        for edge in subgraph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=1, color='rgba(125,125,125,0.5)'),
            hoverinfo='none',
            mode='lines')

        # Nodes
        node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
        
        for node_id in subgraph.nodes():
            x, y = pos[node_id]
            node_x.append(x)
            node_y.append(y)
            holder = G.nodes[node_id]['account_holder_name']
            node_text.append(f"{node_id}<br>{holder}")
            
            if node_id == account_id:
                node_color.append('gold')
                node_size.append(25)
            elif G.nodes[node_id]['is_mule']:
                node_color.append('red')
                node_size.append(15)
            else:
                node_color.append('lightblue')
                node_size.append(12)

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            hoverinfo='text',
            text=node_text,
            marker=dict(
                color=node_color,
                size=node_size,
                line_width=2,
                line_color='white'))

        fig = go.Figure(data=[edge_trace, node_trace],
                        layout=go.Layout(
                            title=f"Transaction Network for {account_id}",
                            showlegend=False,
                            hovermode='closest',
                            margin=dict(b=20,l=5,r=5,t=40),
                            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                            height=600))
        st.plotly_chart(fig, use_container_width=True)
        
        st.caption("🔍 Legend: Gold = Selected Account | Red = Mule Account | Blue = Legitimate Account")

st.markdown("---")
#st.markdown("**System Architecture:** This hybrid detection system combines Machine Learning (Gradient Boosting) with rule-based pattern analysis. It analyzes transaction networks to identify mule accounts used in money laundering schemes by examining transaction frequency, amounts, and network topology.")