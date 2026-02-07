import os
import json
import glob
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# --- 1. LOADING DATA ---
def load_all_graphs(data_folder="data"):
    """
    Reads all assembly.json files and turns them into Graphs.
    """
    json_files = glob.glob(os.path.join(data_folder, "*", "assembly.json"))
    print(f"Found {len(json_files)} files.")
    
    graphs = []
    valid_files = []
    
    for filepath in json_files:
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            G = nx.Graph()
            # Store ID and path for later
            G.graph['id'] = os.path.basename(os.path.dirname(filepath))
            G.graph['image_path'] = os.path.join(os.path.dirname(filepath), "assembly.png")
            G.graph['mass'] = data.get('properties', {}).get('mass', 0.0)
            
            # Add Parts (Nodes)
            occurrences = data.get('occurrences') or {}
            for occ_id in occurrences:
                G.add_node(occ_id)
                
            # Add Joints (Edges)
            joints = data.get('joints') or {}
            for j in joints.values():
                u = j.get('occurrence_one')
                v = j.get('occurrence_two')
                if u and v:
                    G.add_edge(u, v, color='black')

            # Add Contacts (Edges - Touching parts)
            contacts = data.get('contacts') or []
            for c in contacts:
                ent1 = c.get('entity_one', {})
                ent2 = c.get('entity_two', {})
                u = ent1.get('occurrence') or ent1.get('body')
                v = ent2.get('occurrence') or ent2.get('body')
                
                # Only add if both nodes exist or we add them
                if u and v and u != v:
                    if not G.has_node(u): G.add_node(u)
                    if not G.has_node(v): G.add_node(v)
                    
                    # Only add contact edge if no joint edge exists
                    if not G.has_edge(u, v):
                        G.add_edge(u, v, color='pink') # Pink for contact
            
            graphs.append(G)
            valid_files.append(filepath)
            
        except Exception as e:
            # print(f"Skipping broken file: {filepath}")
            pass
            
    return graphs

# --- 2. EXTRACTING FEATURES ---
def get_features(G):
    """
    Turn a Graph into a list of numbers [node_count, edge_count, mass ...]
    """
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    
    # Average connections per node (degree)
    if num_nodes > 0:
        degrees = [d for n, d in G.degree()]
        avg_degree = sum(degrees) / num_nodes
    else:
        avg_degree = 0
        
    mass = G.graph['mass']
    
    # Simple feature vector
    return [num_nodes, num_edges, avg_degree, mass]

# --- 3. VISUALIZATION ---
def show_results(query_graph, match_graphs):
    """
    Plots the query and its matches side-by-side.
    """
    total_plots = 1 + len(match_graphs)
    fig = plt.figure(figsize=(4 * total_plots, 8))
    
    # List of all items to plot: [Query, Match1, Match2, ...]
    all_items = [query_graph] + match_graphs
    titles = ["Query"] + [f"Match {i+1}" for i in range(len(match_graphs))]
    
    for i, G in enumerate(all_items):
        # Top Row: Image
        ax_img = plt.subplot2grid((2, total_plots), (0, i))
        img_path = G.graph['image_path']
        if os.path.exists(img_path):
            img = mpimg.imread(img_path)
            ax_img.imshow(img)
        else:
            ax_img.text(0.5, 0.5, "No Image", ha='center')
        ax_img.set_title(titles[i])
        ax_img.axis('off')
        
        # Bottom Row: Graph
        ax_graph = plt.subplot2grid((2, total_plots), (1, i))
        pos = nx.spring_layout(G, seed=42)
        
        # Colors
        edge_colors = [G[u][v].get('color', 'black') for u,v in G.edges()]
        
        nx.draw(G, pos, ax=ax_graph, node_size=50, node_color='blue', edge_color=edge_colors)
        ax_graph.axis('off')
    
    plt.tight_layout()
    plt.savefig("simple_search_result.png")
    print("Saved result to 'simple_search_result.png'")

# --- 4. MAIN EXECUTION ---
if __name__ == "__main__":
    print("--- SIMPLE CAD SEARCH ---")
    
    # 1. Load
    print("Loading Data...")
    graphs = load_all_graphs("data")
    if not graphs:
        print("No data found! Make sure you ran download_data.py first.")
        exit()
        
    # 2. Features
    print("Extracting Features...")
    feature_list = []
    for G in graphs:
        feature_list.append(get_features(G))
    
    X = np.array(feature_list)
    
    # Normalize (Scale numbers to be fair)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Train Search Engine
    print("Training Model...")
    # n_neighbors=6 because the first match is always itself
    model = NearestNeighbors(n_neighbors=6, metric='cosine')
    model.fit(X_scaled)
    
    # 4. Run Search
    # Pick random query
    import random
    query_idx = random.randint(0, len(graphs)-1)
    query_graph = graphs[query_idx]
    query_vec = X_scaled[query_idx]
    
    print(f"Querying for ID: {query_graph.graph['id']}")
    
    distances, indices = model.kneighbors([query_vec])
    
    # Get matched graph objects (skip index 0 which is the query itself)
    matches = []
    for idx in indices[0][1:]:
        matches.append(graphs[idx])
        
    # 5. Show
    show_results(query_graph, matches)
    print("Done!")

