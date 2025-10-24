# Project Story – Matching and Grouping Websites by Logo Similarity (Without ML)

The starting point was the requirement:  
**“Match and group websites by the similarity of their logos, without using machine learning.”**

---

### Step 1 – Getting the Logos

The first major challenge was **how to obtain the logos** for the ~3500 provided domains.  
At first, I thought about using **Google Image Search** — fetching around 5 images per domain and selecting the most representative one based on frequency.  
After some research, I kept the same concept but switched to **DuckDuckGo’s image API**, which allowed me to programmatically retrieve images without authentication limits.

To make the process more reliable, I added several **fallback strategies** that try to extract the logo directly from:
- the website’s `<link rel="icon">` or `og:image` metadata,  
- the **Clearbit logo API**,  
- and, if all fail, a **DuckDuckGo image search** as a last resort.

This ensured that even if some domains didn’t have a visible favicon or metadata, a representative logo could still be found.

---

### Step 2 – Grouping Without ML

Once the logos were obtained, the next challenge was **how to cluster them without any ML model**.  
I decided to rely entirely on **handcrafted visual similarity metrics** that capture different aspects of the image:

- `phash` → for structural similarity (overall shape and layout)  
- `color palette` → to capture dominant colors  
- `ORB keypoints` → to detect geometric and texture-based similarities  

Each of these metrics provides a unique perspective on the visual appearance of a logo.  
I then **aggregated them using weighted scores** (`hash=0.35, palette=0.25, orb=0.40`) to form a single similarity measure.

Using these scores, I built a **similarity graph** where two domains are connected if their overall score exceeds a chosen threshold.  
Finally, I used **NetworkX** to extract **connected components**, which represent clusters of visually similar logos.

---

### Step 3 – The Final Pipeline

The resulting system is a fully automated pipeline that:
1. Fetches and normalizes website logos,  
2. Extracts handcrafted visual features,  
3. Builds a similarity graph,  
4. Saves both the clusters and their grouped images locally for visual inspection.

---

### Personal Note

From my perspective, the project could be improved by integrating **machine learning algorithms** to detect deeper and more abstract similarities between logos.  
However, the current approach successfully demonstrates that **strong results can be achieved using pure algorithmic and image-processing techniques**, without relying on pre-trained models.