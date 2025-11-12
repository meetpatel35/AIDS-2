# Graph Data Analytics using NetworkX for Social Network Analysis

import networkx as nx
import matplotlib.pyplot as plt

# Create a social network graph
G = nx.Graph()

# Add users (nodes)
users = ["Alice", "Bob", "Charlie", "David", "Eva", "Frank", "Grace", "Helen"]
G.add_nodes_from(users)

# Add relationships (edges)
connections = [
    ("Alice", "Bob"),
    ("Alice", "Charlie"),
    ("Bob", "David"),
    ("Charlie", "David"),
    ("David", "Eva"),
    ("Eva", "Frank"),
    ("Frank", "Grace"),
    ("Grace", "Helen"),
    ("Helen", "Alice"),  # loop back to form a community
    ("Bob", "Grace"),
]
G.add_edges_from(connections)

# --- Graph Analysis ---

print("📊 Basic Graph Info:")
print(nx.info(G))

# Degree (number of connections each user has)
degree_dict = dict(G.degree())
print("\nNode Degrees:", degree_dict)

# Centrality measures
degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G)
closeness_centrality = nx.closeness_centrality(G)

print("\n🔹 Degree Centrality:", degree_centrality)
print("🔹 Betweenness Centrality:", betweenness_centrality)
print("🔹 Closeness Centrality:", closeness_centrality)

# Detect communities (using greedy modularity)
from networkx.algorithms.community import greedy_modularity_communities
communities = list(greedy_modularity_communities(G))
print("\n👥 Detected Communities:")
for i, community in enumerate(communities, 1):
    print(f"Community {i}: {list(community)}")

# --- Visualization ---
plt.figure(figsize=(8,6))
pos = nx.spring_layout(G, seed=42)
nx.draw_networkx_nodes(G, pos, node_color='skyblue', node_size=800)
nx.draw_networkx_edges(G, pos, width=2, alpha=0.5)
nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
plt.title("Social Network Graph - Community & Centrality Analysis", fontsize=14)
plt.axis('off')
plt.show()
