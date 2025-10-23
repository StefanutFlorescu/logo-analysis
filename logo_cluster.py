import os, io, requests
import shutil
import pandas as pd
from PIL import Image
import imagehash
import numpy as np
import cv2
import networkx as nx
from cairosvg import svg2png
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from ddgs import DDGS
from collections import Counter
import json

# config 
PARQUET_PATH = "logos.snappy.parquet"
OUTPUT_CLUSTERS_PATH = "clusters.json" 
LOGOS_DIR = "logos_test" 
CLUSTERS_DIR = "clusters"
NORMALIZED_SIZE = (256,256)
# weights for similarity aggregation
WEIGHTS = {"hash":0.35, "palette":0.25, "orb":0.40}
SIM_THRESHOLD = 0.65

os.makedirs(LOGOS_DIR, exist_ok=True)

# fallback if the logos are hard to find
# in this function, we simply search on the web for the website
# and we compare the first 5 images and try to keep the most
# recurring one 
def fetch_logo_from_web(domain, num_images=5):
    query = f"{domain} logo"
    print(f"[INFO] Search on DuckDuckGo for {domain}...")
    try:
        with DDGS() as ddgs:
            results = list(ddgs.images(query, max_results=num_images, safesearch='moderate'))
    except Exception as e:
        print(f"[WARN] error in searching on DuckDuckGo for {domain}: {e}")
        return None, None

    if not results:
        print(f"[WARN] No image found {domain} on DuckDuckGo.")
        return None, None

    images, urls = [], []
    for r in results[:num_images]:
        try:
            url = r.get("image") or r.get("thumbnail")
            if not url:
                continue
            b = fetch_image_bytes(url)
            img = load_image_from_bytes(b)
            img = normalize_img(img)
            images.append(img)
            urls.append(url)
        except Exception:
            continue

    if not images:
        return None, None

    # Searching for the most common image by phash
    hashes = [phash_feature(im) for im in images]
    most_common_hash = Counter(hashes).most_common(1)[0][0]
    for i, h in enumerate(hashes):
        if h == most_common_hash:
            return images[i], urls[i]

    return images[0], urls[0]


# fetch & load 
# actually downloads the image
def fetch_image_bytes(url):
    r = requests.get(url, timeout=8)
    r.raise_for_status()
    return r.content

# try to find the image within the html code
def fetch_logo_from_page(url):
    try:
        r = requests.get(url, timeout=6)
        soup = BeautifulSoup(r.text, "html.parser")
        # try link rel icons
        for rel in ["icon", "shortcut icon", "apple-touch-icon", "apple-touch-icon-precomposed"]:
            tag = soup.find("link", rel=lambda x: x and rel in x.lower())
            if tag and tag.get("href"):
                return urljoin(url, tag["href"])
        og = soup.find("meta", property="og:image")
        if og and og.get("content"):
            return og["content"]
    except Exception:
        return None
    return None

# convert the image to rgba
def load_image_from_bytes(bts):
    txt = bts[:512].lower()
    if b"<?xml" in txt or b"<svg" in txt:
        png = svg2png(bytestring=bts, output_width=512, output_height=512)
        return Image.open(io.BytesIO(png)).convert("RGBA")
    return Image.open(io.BytesIO(bts)).convert("RGBA")

# redimensionate the image into a sqare 256 x 256
def normalize_img(pil_img, size=NORMALIZED_SIZE):
    pil_img.thumbnail(size, Image.LANCZOS)
    bg = Image.new("RGBA", size, (255,255,255,0))
    bg.paste(pil_img, ((size[0]-pil_img.width)//2, (size[1]-pil_img.height)//2), pil_img)
    return bg

# features processing
# compute the perceptual hash (pHash) of the image
# pHash captures the visual structure of the image so similar logos
# will have similar hash values, even if their size or colors differ
def phash_feature(pil_img):
    return imagehash.phash(pil_img.convert("RGB"))


# extract the dominant color palette of the image
# converts image pixels to RGB values and finds the top 'k' most frequent colors
# returns a normalized vector of dominant colors (useful for color-based similarity)
def color_palette_feature(pil_img, k=4):
    arr = np.array(pil_img.convert("RGB")).reshape(-1,3).astype(np.float32)
    if arr.shape[0] > 3000:
        idx = np.random.choice(arr.shape[0], 3000, replace=False)
        arr = arr[idx]
    _, labels, centers = cv2.kmeans(arr, k, None,
                                   (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0),
                                   10, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(int)
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    vec = centers[order].flatten() / 255.0
    return vec

# detect local keypoints and compute their descriptors using ORB (Oriented FAST and Rotated BRIEF)
# these descriptors capture the geometric and texture-based structure of the logo
# useful for comparing the shape or form of two logos regardless of color
def orb_feature(pil_img):
    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(500)
    kp, des = orb.detectAndCompute(gray, None)
    return kp, des

# processing the image similarities based on our
# compare two images based on their perceptual hash (pHash)
# computes Hamming distance between hash bits and converts it to a similarity score (0.0 - 1.0)
def phash_similarity(h1, h2):
    hd = (h1 - h2)
    max_bits = h1.hash.size
    return 1.0 - (hd / max_bits)

# compare two images based on their dominant color palettes
# uses normalized Euclidean (L2) distance and converts it to a similarity score (0.0 - 1.0)
def palette_similarity(p1, p2):
    return 1.0 - np.linalg.norm(np.array(p1)-np.array(p2)) / np.sqrt(len(p1))

# compare two images based on ORB keypoint descriptors
# uses Brute-Force matcher with Hamming distance and Lowe's ratio test (0.75)
# returns a normalized similarity score based on the proportion of good matches
def orb_similarity(des1, des2):
    if des1 is None or des2 is None: return 0.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        matches = bf.knnMatch(des1, des2, k=2)
    except Exception:
        return 0.0
    good = 0
    for m_n in matches:
        if len(m_n) < 2: continue
        m, n = m_n
        if m.distance < 0.75 * n.distance:
            good += 1
    denom = min(len(des1), len(des2))
    if denom == 0: return 0.0
    return min(1.0, good / denom)

# pipeline
# load domains from a parquet file and return a list of records
# each record is a dict with a single 'domain' key
# limit the number of domains for testing
def build_dataset_from_parquet(parquet_path, limit=5000):
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    if "domain" not in df.columns:
        raise ValueError("Column 'domain' not found in parquet file.")
    domains = df["domain"].dropna().unique()[:limit].tolist()
    records = [{"domain": d.strip()} for d in domains if isinstance(d, str) and d.strip()]
    return records


# try to fetch the logo for a domain using multiple methods:
# 1. Provided logo URL
# 2. Clearbit API
# 3. Scraping the main page for icons or OG image
# 4. Favicon
# if all fail, fallback to DuckDuckGo image search
# normalize the image for consistent processing
def fetch_and_prepare_logo(entry):
    domain = entry["domain"]
    # priority: provided logo_url -> clearbit -> page scraping -> favicon
    cand_urls = []
    if entry.get("logo_url"):
        cand_urls.append(entry["logo_url"])
    cand_urls.append(f"https://logo.clearbit.com/{domain}")
    cand_urls.append(f"https://{domain}")
    cand_urls.append(f"https://{domain}/favicon.ico")
    last_exc = None
    for u in cand_urls:
        try:
            # if it's a page, try to fetch icon from page
            if u.startswith("http") and (u.endswith(".html") or uparse_path_is_page(u:=u)):
                page_logo = fetch_logo_from_page(u)
                if page_logo:
                    u = page_logo
            b = fetch_image_bytes(u)
            img = load_image_from_bytes(b)
            img = normalize_img(img)
            return img, u
        except Exception as e:
            last_exc = e
            continue
    # failed
    # return None, None
    print(f"[INFO] logo not found {domain}, trying on DuckDuckGo...")
    return fetch_logo_from_web(domain)

# check if a URL points to a page (not just a favicon)
def uparse_path_is_page(u):
    parsed = urlparse(u)
    return parsed.path and parsed.path != "/favicon.ico"

# for each domain, fetch the logo, save it locally,
# and extract all visual features (phash, color palette, ORB keypoints/descriptors)
# return a dict with features for all domains
def extract_features_for_records(records):
    data = {}
    for r in records:
        domain = r["domain"]
        img, source_url = fetch_and_prepare_logo(r)
        if img is None:
            print(f"[WARN] no logo for {domain}")
            continue
        
        save_path = save_logo_local(img, domain)
        print(f"[INFO] saved logo for {domain} -> {save_path}")

        ph = phash_feature(img)
        pal = color_palette_feature(img, k=4)
        kp, des = orb_feature(img)
        data[domain] = {
            "img": img,
            "source_url": source_url,
            "phash": ph,
            "palette": pal,
            "kp": kp,
            "des": des
        }
    return data

# build a similarity graph where nodes are domains
# edges are created if the combined similarity score between two logos
# (weighted sum of phash, color palette, and ORB similarity) exceeds the threshold
def build_similarity_graph(data, weights=WEIGHTS, threshold=SIM_THRESHOLD):
    keys = list(data.keys())
    G = nx.Graph()
    G.add_nodes_from(keys)
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            a, b = keys[i], keys[j]
            s_hash = phash_similarity(data[a]["phash"], data[b]["phash"])
            s_palette = palette_similarity(data[a]["palette"], data[b]["palette"])
            s_orb = orb_similarity(data[a]["des"], data[b]["des"])
            S = weights["hash"]*s_hash + weights["palette"]*s_palette + weights["orb"]*s_orb
            if S >= threshold:
                G.add_edge(a,b,weight=round(float(S),3))
    return G


# save the image on the local drive
def save_logo_local(img, domain):
    safe_name = domain.replace("/", "_").replace(":", "_")
    path = os.path.join(LOGOS_DIR, f"{safe_name}.png")
    img.save(path)
    return path

# saving the images to the correct cluster to see them
def save_clusters_local(clusters, data):
    if os.path.exists(CLUSTERS_DIR):
        shutil.rmtree(CLUSTERS_DIR)
    os.makedirs(CLUSTERS_DIR, exist_ok=True)

    for i, cluster in enumerate(clusters, start=1):
        folder = os.path.join(CLUSTERS_DIR, f"cluster_{i}")
        os.makedirs(folder, exist_ok=True)
        for domain in cluster:
            if domain in data:
                img = data[domain]["img"]
                safe_name = domain.replace("/", "_").replace(":", "_")
                path = os.path.join(folder, f"{safe_name}.png")
                img.save(path)
    print(f"[INFO] saved {len(clusters)} clusters in '{CLUSTERS_DIR}'")

# ---------------- main ----------------
def main():
    print("[INFO] reading parquet...")
    records = build_dataset_from_parquet(PARQUET_PATH)
    print(f"[INFO] inferred {len(records)} candidate domains")
    data = extract_features_for_records(records)
    print(f"[INFO] extracted features for {len(data)} domains")
    G = build_similarity_graph(data)
    clusters = list(nx.connected_components(G))
    # sort clusters by size desc
    clusters_sorted = sorted([list(c) for c in clusters], key=lambda x: -len(x))
    for i, c in enumerate(clusters_sorted):
        print(f"Cluster {i+1} (size {len(c)}): {c[:10]}")
    with open(OUTPUT_CLUSTERS_PATH, "w") as f:
        json.dump(clusters_sorted, f, indent=2)
    print(f"[INFO] written clusters to {OUTPUT_CLUSTERS_PATH}")
    clusters = list(nx.connected_components(G))
    clusters_sorted = sorted([list(c) for c in clusters], key=lambda x: -len(x))
    save_clusters_local(clusters_sorted, data)

if __name__ == "__main__":
    main()
