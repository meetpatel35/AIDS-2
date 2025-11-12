# --- TEXT, GRAPH, and SPATIAL DATA HANDLING DEMO ---

# 📘 TEXT HANDLING
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# download nltk resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

text = "Python is an amazing language for Natural Language Processing (NLP)!"
clean_text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
tokens = word_tokenize(clean_text)
filtered_tokens = [w for w in tokens if w not in stopwords.words('english')]
print("📝 Cleaned Text Tokens:", filtered_tokens)

# 🔗 GRAPH HANDLING
import networkx as nx
import matplotlib.pyplot as plt

G = nx.Graph()
G.add_edges_from([("Python", "NLP"), ("Python", "Data"), ("NLP", "AI")])
print("\n🔗 Graph Nodes:", G.nodes())
print("🔗 Graph Edges:", G.edges())
print("🔗 Node Degrees:", dict(G.degree()))

plt.figure(figsize=(5,4))
nx.draw(G, with_labels=True, node_color='skyblue', node_size=1200, font_size=10)
plt.title("Graph Example")
plt.show()

# 🌍 SPATIAL DATA HANDLING
import geopandas as gpd
from shapely.geometry import Point

# Create simple GeoDataFrame
data = {'City': ['Delhi', 'Mumbai', 'Chennai'],
        'Latitude': [28.6139, 19.0760, 13.0827],
        'Longitude': [77.2090, 72.8777, 80.2707]}

gdf = gpd.GeoDataFrame(data, geometry=[Point(xy) for xy in zip(data['Longitude'], data['Latitude'])])
print("\n🌍 Spatial GeoDataFrame:\n", gdf)

# Plot map
world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
ax = world.plot(color='lightgrey', figsize=(7,4))
gdf.plot(ax=ax, color='red', markersize=50)
plt.title("Spatial Data: Indian Cities")
plt.show()
