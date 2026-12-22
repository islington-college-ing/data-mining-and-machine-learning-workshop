# Week 6 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5 and 8 of the [lecture notes](lecture-notes.md).
- Bring a pen and paper. Step 1 is done by hand.
- Notebooks 2 and 3 download two small public files the first time you run them, so check your internet connection.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | Two rounds of K-Means by hand (Step 1) | Paper, then notebook 1, section 5 |
| 0:15 | Every round drawn, and bad starts (Step 2) | Notebook 1, sections 4, 6 and 7 |
| 0:35 | Choosing $k$, with and without real groups (Step 3) | Notebook 1, section 7 |
| 0:45 | Dendrograms and DBSCAN (Step 4) | Notebook 2, sections 4-7 |
| 1:10 | Short break | |
| 1:15 | Noise as anomalies (Step 5) | Notebook 2, section 8 |
| 1:25 | Customer segmentation (Step 6) | Notebook 3 |
| 1:50 | Wrap-up questions | Below |

## Steps

### Step 1. K-Means by hand

Take the six points in Example 1 of the notes. Cover the answer. Do round 1 on paper: distances, labels, new centroids. Then run section 5 of [`01_kmeans.ipynb`](notebooks/01_kmeans.ipynb) and compare.

**Expected output:** new centroids (1, 2) and (5, 3.25), with inertia 24.75.

### Step 2. Starts matter

Run sections 4, 6 and 7 (experiment A).

**Expected output:** `KMeansScratch` and scikit-learn reach the same inertia, with an ARI of 1.000. K-means++ reaches the best answer about twice as often as random starts.

**Checkpoint A.** Look at the worst random start. Point to a place where several centroids share one group. Explain why no later step can repair it.

### Step 3. Choose $k$

Run experiment B. **Before** you look at the second line on each chart, decide which $k$ you would pick for the random points.

**Checkpoint B.** Explain to another pair how you can tell, from the charts, that the random points have no groups.

### Step 4. Trees and crowds

Open [`02_hierarchical_and_dbscan.ipynb`](notebooks/02_hierarchical_and_dbscan.ipynb) and run sections 4 to 7. In section 5, label points A to H on paper before you run the cell.

**Expected output:** six core points, one border point (D) and one noise point (H).

**Checkpoint C.** In the sixteen small plots, find one method that fails and say which of its assumptions was broken.

### Step 5. Noise as anomalies

Run section 8. Change `MIN_SAMPLES` to 10, then 50, and fill in the table.

| `min_samples` | `eps` | Flagged | Precision | Recall |
|---:|---:|---:|---:|---:|
| 20 | 1.5 | | | |
| 10 | 1.5 | | | |
| 50 | 1.5 | | | |

### Step 6. Segment the customers

Open [`03_customer_segmentation.ipynb`](notebooks/03_customer_segmentation.ipynb). Run sections 4 to 6, then **stop**. Write your own names for the four segments before you read ours. Then run sections 7 to 9.

**Expected output:** the highest silhouette is about 0.61 at $k = 4$. The final ARI with the hidden answer is above 0.99.

**Checkpoint D.** In section 8, set `SCALE = False`. Record the silhouette and the ARI.

| Columns | Logs | Scaled | Silhouette | ARI with section 6 |
|---|---|---|---:|---:|
| Three | Yes | Yes | | |
| Three | Yes | No | | |
| Three | No | No | | |
| Your choice | | | | |

Is the highest silhouette also the highest ARI?

## Wrap-up questions

1. Which decision changed your results most: the algorithm, the scaling or $k$?
2. The telecom data had no clear $k$. What would you tell the marketing manager?
3. Name one customer group that your segments could treat unfairly.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the setup cell at the top of the notebook first |
| `Could not download ...` | Check the connection. The message shows the address and where to save the file by hand. |
| Your cluster numbers differ from a friend's | This is normal. Compare the profiles, or use ARI. |
| `ValueError: Input X contains NaN` | Fill or drop the missing values first (Week 2) |
| DBSCAN gives only -1 | `eps` is too small or `min_samples` is too large. Draw the k-distance plot. |
| DBSCAN gives one giant cluster | `eps` is too large |
| Memory error with agglomerative clustering | Use a sample of rows. It stores a distance for every pair. |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Zaki and Meira (2020), chapter 8.
- Keep a supermarket receipt. You will use it in Week 7.
