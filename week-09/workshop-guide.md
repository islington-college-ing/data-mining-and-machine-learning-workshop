# Week 9 workshop guide

**Two hours in the lab.** Work in pairs. One person types and the other checks, then swap at each checkpoint.

## Before you start

- Read sections 5 and 8 of the [lecture notes](lecture-notes.md).
- Bring pen and paper for Step 1.
- Notebook 2 is the slowest. Start its cells while you discuss the previous step.

## Plan for the session

| Time | Activity | Where |
|---:|---|---|
| 0:00 | PCA on five students by hand (Step 1) | Paper, then notebook 1, section 5 |
| 0:15 | Loadings and rebuilt digits (Step 2) | Notebook 1, sections 6-7A |
| 0:35 | Accuracy, time and the batch effect (Step 3) | Notebook 1, sections 7B-7C |
| 0:50 | t-SNE maps and false clusters (Step 4) | Notebook 2, sections 4 and 7 |
| 1:15 | Short break | |
| 1:20 | Selection and leakage (Step 5) | Notebook 3, sections 4 and 7A-7B |
| 1:40 | Build your own feature (Step 6) | Notebook 3, section 7D |
| 1:50 | Wrap-up questions | Below |

## Steps

### Step 1. PCA by hand

Use the five pairs of marks in Example 1 of the notes. Cover the answers. Find the means, the covariance matrix and both eigenvalues. Then run section 5 of [`01_pca.ipynb`](notebooks/01_pca.ipynb).

**Expected output:** eigenvalues 4.5 and 0.5, and 90% of the variance in the first component.

**Checkpoint A.** Explain to your partner what the second component says about a student.

### Step 2. Read the loadings and rebuild digits

Run sections 6 and 7A.

**Expected output:** four of eight housing components keep more than 90%. For the digits, 84 of 784 components keep 90%.

**Checkpoint B.** Cover our explanation. Give each of the first three housing components a name, using only the loadings table.

### Step 3. Is it worth it?

Run sections 7B and 7C. Fill in the table from your own results.

| Components | KNN accuracy | SVM accuracy | SVM seconds (fit and predict) |
|---:|---:|---:|---:|
| 10 | | | |
| 30 | | | |
| 150 | | | |
| 784 | | | |

**Checkpoint C.** PC1 of the gene data keeps a third of the variance and cannot separate the tissues. Explain why this is possible.

### Step 4. Maps you can and cannot trust

Open [`02_tsne_and_visualization.ipynb`](notebooks/02_tsne_and_visualization.ipynb). Run section 4 and the three experiments in section 7. **Before** you read the title of the noise figure, ask your partner how many clusters they can see.

**Checkpoint D.** Write a caption for the digit map in two sentences. Your partner must find nothing false in it.

### Step 5. The leak

Open [`03_feature_selection_and_engineering.ipynb`](notebooks/03_feature_selection_and_engineering.ipynb). Run sections 4 and 7A. Then use section 8 to fill in the table. All labels here are meaningless, so an honest score is about 0.33.

| Samples | Genes kept | Leaked | Honest |
|---:|---:|---:|---:|
| 40 | 50 | | |
| 40 | 5 | | |
| 90 | 50 | | |
| 180 | 50 | | |

**Checkpoint E.** Point to the exact line of code that causes the leak, and to the line that prevents it.

### Step 6. Build a feature

In section 7D, add one new column to `engineer_loans` or `engineer_hotel`. Write your reason as a comment **before** you run it. Did it help in most folds?

## Wrap-up questions

1. When would you choose ten original columns instead of ten principal components?
2. What would make you trust groups that you see on a t-SNE map?
3. Which step this week could most easily lead to a false scientific claim?

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'dmml'` | Run the setup cell at the top of the notebook first |
| t-SNE takes several minutes | Use fewer rows, and reduce to 50 components with PCA first |
| `perplexity must be less than n_samples` | Lower the perplexity or use more rows |
| Your component has the opposite sign | This is normal. An axis can point either way. |
| `ValueError: Input X contains NaN` | Drop or fill the missing values first (Week 2) |
| Your t-SNE map looks different from ours | This is normal across versions and computers. The neighbour groups should be similar. |

## Before next week

- Finish the beginner and intermediate [exercises](exercises/exercises.md).
- Read Géron (2019), chapter 14.
