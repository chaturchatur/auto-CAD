# CAD Assembly Similarity Search

This project implements an unsupervised machine learning system to find functionally similar CAD assemblies based on their kinematic structure.

## Structure

- `src/download_data.py`: Downloads a shard of the Autodesk Fusion 360 Gallery Dataset.
- `src/data_loader.py`: Parses `assembly.json` files into NetworkX graphs (Nodes=Parts, Edges=Joints).
- `src/feature_extractor.py`: Extracts topological features (joint counts, degree stats, etc.) from graphs.
- `src/search_engine.py`: Builds a Nearest Neighbors index and performs similarity search.
- `src/visualize_results.py`: Visualizes a query assembly and its top matches side-by-side.

## Setup

1. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Download Data

Downloads ~1.1GB of data to `data/`.

```bash
python src/download_data.py
```

### 2. Run Visualization / Search demo

Finds a random assembly and shows similar designs.

```bash
PYTHONPATH=. python src/visualize_results.py --random
```

Or query a specific ID:

```bash
PYTHONPATH=. python src/visualize_results.py --query_id <ASSEMBLY_ID>
```

## Methodology

- **Graph Construction**: Assemblies are modeled as graphs.
  - **Nodes**: Occurrences (Parts) and Root Bodies.
  - **Edges**: Joints (Kinematic constraints).
- **Features**:
  - Joint Type Histograms (Revolute, Slider, Rigid, etc.)
  - Graph Topology (Node count, Edge count, Connected Components, Average Degree).
- **Similarity**: Cosine similarity on normalized feature vectors.
