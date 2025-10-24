# Logo Similarity Clustering

This project automatically collects, analyzes, and clusters **company logos** based on their **visual similarity**.  
It downloads logos from the web (via [Clearbit](https://clearbit.com/logo), website scraping, and DuckDuckGo),  
extracts visual features (pHash, color palette, and ORB descriptors),  
and groups similar logos using a weighted similarity graph.
---

## Features

- **Automatic logo fetching**
  - From URLs provided in a `.parquet` file  
  - From [Clearbit Logo API](https://clearbit.com/logo)  
  - From the website’s favicon or `<link rel="icon">` tags  
  - From DuckDuckGo image search (fallback)

- **Feature extraction**
  - **Perceptual Hash (pHash):** captures overall visual structure  
  - **Color Palette :** extracts dominant colors  
  - **ORB Descriptors:** detect and compare local patterns

- **Similarity graph**
  - Computes pairwise similarities between logos  
  - Combines multiple metrics with configurable weights  
  - Groups logos into clusters using `networkx` connected components

- **Output**
  - Saves all normalized logos locally (`logos_test/`)  
  - Exports clusters in:
    - JSON format (`clusters.json`)
    - Folder structure (`clusters/cluster_1/`, `cluster_2/`, …)

---
## Known Issues

- The first cluster often contains incorrect logos because of logo extraction errors.

## Configuration

The configuration section at the top of the script defines the main parameters:

| Variable | Description | Default |
|-----------|-------------|----------|
| `PARQUET_PATH` | Input `.parquet` file containing domains | `logos.snappy.parquet` |
| `LOGOS_DIR` | Folder where downloaded logos are stored | `logos_test` |
| `CLUSTERS_DIR` | Folder where clustered logos are stored | `clusters` |
| `NORMALIZED_SIZE` | Target logo size | `(256, 256)` |
| `WEIGHTS` | Weights for similarity aggregation | `{hash: 0.35, palette: 0.25, orb: 0.40}` |
| `SIM_THRESHOLD` | Minimum similarity for connection | `0.65` |

---

## How It Works

1. **Load dataset:**  
   Reads domains from a `.parquet` file (`pandas`).

2. **Fetch logos:**  
   For each domain:
   - Try Clearbit (`https://logo.clearbit.com/{domain}`)  
   - Try favicon or `<link rel="icon">` tags  
   - Fallback: DuckDuckGo image search  

3. **Normalize images:**  
   Converts images to 256×256 RGBA format and centers them.

4. **Extract features:**  
   - Compute **pHash**, **color palette**, and **ORB descriptors**.

5. **Compute similarities:**  
   Compare each pair of logos using weighted metrics.

6. **Build graph:**  
   Add edges between similar logos (score ≥ `SIM_THRESHOLD`).

7. **Cluster:**  
   Connected components = clusters of similar logos.

8. **Save results:**  
   - JSON summary of clusters (`clusters.json`)  
   - Logo images grouped in folders (`clusters/cluster_i/`)

---
## Requirements

Install the required dependencies with:

```bash
pip install pandas pillow imagehash numpy opencv-python networkx cairosvg tldextract beautifulsoup4 requests ddgs
```
[Read the full project story here.](Story.md)