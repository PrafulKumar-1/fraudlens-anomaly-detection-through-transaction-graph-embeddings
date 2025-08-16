import pandas as pd
import numpy as np
import networkx as nx
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

# Generate synthetic transaction data
def generate_synthetic_data(n_transactions=1000):
    np.random.seed(42)
    data = {
        'transaction_id': range(n_transactions),
        'user_id': np.random.randint(1, 101, n_transactions),
        'merchant_id': np.random.randint(1, 51, n_transactions),
        'amount': np.random.uniform(10, 200, n_transactions),
        'timestamp': np.random.randint(1600000000, 1640000000, n_transactions),
        'is_fraud': np.random.choice([0, 1], n_transactions, p=[0.95, 0.05])
    }
    return pd.DataFrame(data)

# Create transaction graph
def create_transaction_graph(df):
    G = nx.Graph()
    for index, row in df.iterrows():
        user_id = row['user_id']
        merchant_id = row['merchant_id'] + 1000  # Ensure merchant IDs are distinct from user IDs
        amount = row['amount']
        is_fraud = row['is_fraud']

        # Add nodes
        if not G.has_node(user_id):
            G.add_node(user_id, type='user')
        if not G.has_node(merchant_id):
            G.add_node(merchant_id, type='merchant')

        # Add edge with transaction amount as weight and fraud label as attribute
        G.add_edge(user_id, merchant_id, weight=amount, is_fraud=is_fraud)
    return G

# Prepare data for GNN
def prepare_data_for_gnn(graph, df):
    # Node features (simple one-hot encoding for user/merchant type)
    node_features = []
    for node in graph.nodes():
        if node <= 100:  # User node
            node_features.append([1, 0])
        else:  # Merchant node
            node_features.append([0, 1])
    node_features = torch.tensor(node_features, dtype=torch.float)

    # Edge index (COO format)
    edge_index = torch.tensor(list(graph.edges)).t().contiguous()

    # Edge attributes (transaction amount)
    edge_attr = torch.tensor([[graph[u][v]['weight']] for u, v in graph.edges()], dtype=torch.float)

    # Node labels (fraud labels - 1 if any connected transaction is fraud, 0 otherwise)
    node_labels = []
    for node in graph.nodes():
        fraud_edges = [data['is_fraud'] for u, v, data in graph.edges(node, data=True) if data['is_fraud'] == 1]
        if len(fraud_edges) > 0:
            node_labels.append(1)
        else:
            node_labels.append(0)
    node_labels = torch.tensor(node_labels, dtype=torch.long)

    data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr, y=node_labels)
    return data

# Define GCN model
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels, num_classes):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, num_classes)

    def forward(self, x, edge_index, edge_attr):
        x = self.conv1(x, edge_index, edge_attr).relu()
        x = self.conv2(x, edge_index, edge_attr)
        return x

# Main function
def main():
    # Generate synthetic data
    df = generate_synthetic_data()

    # Create transaction graph
    graph = create_transaction_graph(df)

    # Prepare data for GNN
    data = prepare_data_for_gnn(graph, df)

    # Split data into training and testing sets (simple split based on node indices)
    num_nodes = data.num_nodes
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_size = int(0.8 * num_nodes)
    train_mask[:train_size] = True
    test_mask[train_size:] = True
    data.train_mask = train_mask
    data.test_mask = test_mask

    # Initialize and train the GCN model
    model = GCN(num_node_features=data.num_node_features, hidden_channels=16, num_classes=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(100):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.edge_attr)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        if epoch % 20 == 0:
            print(f'Epoch {epoch}: Loss = {loss.item():.4f}')

    # Evaluate the model
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index, data.edge_attr)
        pred = out.argmax(dim=1)
        test_correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
        test_acc = int(test_correct) / int(data.test_mask.sum())
        print(f'Test Accuracy: {test_acc:.4f}')

        # Calculate AUC (requires probabilities)
        probabilities = F.softmax(out[data.test_mask], dim=1)[:, 1]  # Probability of being fraudulent
        auc = roc_auc_score(data.y[data.test_mask].cpu().numpy(), probabilities.cpu().numpy())
        print(f'Test AUC: {auc:.4f}')

if __name__ == "__main__":
    main()