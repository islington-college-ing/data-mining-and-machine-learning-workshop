# Week 6 exercises

[Week 6 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of any notebook from this week.

## Beginner: check the ideas

**B1.** For each task, say whether clustering is suitable. If it is not, name what to use instead.
a) Group news articles that nobody has labelled. b) Predict whether a customer will leave, using five years of records that show who left. c) Find groups of villages with similar farming conditions. d) Predict next month's sales.

**B2.** *(Numerical)* For the points $a = (2, 3, 1)$ and $b = (5, 7, 1)$, calculate the Euclidean and the Manhattan distance.

**B3.** *(Python)* Load `nepal_retail_customers`. Find the customer nearest to the first row, using `recency_days`, `visits_per_year` and `annual_spend_npr`. Do it once on raw values and once on standardized values. Is it the same customer? Why?

**B4.** The inertia for $k$ = 1 to 7 is 900, 520, 210, 180, 160, 145 and 133. Which $k$ does the elbow method suggest? What else would you check before you decide?

**B5.** *(Numerical)* Seven shops lie along one road at 1, 2, 3, 6, 7, 8 and 15 km. With `eps = 1` km and `min_samples = 3` (counting the point itself), label each shop as core, border or noise. How many clusters are there?

## Intermediate: use and change the code

**I1.** *(Numerical)* Use K-Means with $k = 2$ on the values 2, 3, 4, 10, 11, 12 and 20. Start with centroids 2 and 4. Show every round until the labels stop changing. Give the final inertia. Check it with Python.

**I2.** *(Numerical and Python)* Four customers live at 0, 1, 5 and 10 km. K-means++ has chosen 0 as the first centroid. Calculate the probability that each of the others is chosen next. Check your answer by simulating 10,000 draws.

**I3.** *(Python)* Take a random sample of 60 rows from the prepared retail data. Draw a Ward dendrogram. Where would you cut it? Compare the clusters from that cut with K-Means on the same rows, using ARI.

**I4.** *(Algorithm selection)* Choose K-Means, hierarchical clustering or DBSCAN for each case. Give one reason and one risk.
a) 2 million bank customers, 8 numeric columns, everyone must be in a group. b) 40 languages, and a linguist wants to see how closely they are related. c) GPS points of road accidents, to find dangerous stretches of road. d) Sensor readings, to find the unusual ones.

## Advanced: analyze and evaluate

**A1.** *(Numerical and Python)* Six customers have true groups A, A, A, B, B, B. A method gives the labels 0, 0, 1, 1, 1, 1. Calculate the ARI by hand from the table of counts. Then write a function `my_ari` and test it against scikit-learn.

**A2.** *(Python and critical evaluation)* Run K-Means ($k = 2$) and DBSCAN on the two moons from notebook 2. Compare the silhouette score and the ARI of each. Which method wins on each measure? What does this tell you about the silhouette score?

**A3.** *(Critical evaluation)* A consultant writes: "Our AI found seven natural customer types. We chose seven because inertia was lowest at seven, out of $k$ = 2 to 7. The silhouette was 0.19. Segment 5 is made of low-value customers, so we recommend ending support for them." List five problems with this report, and say what you would ask for instead.

**A4.** *(Discussion, Master's level)* Kleinberg (2002) proved that no clustering method can satisfy three reasonable-sounding conditions at once. Hennig (2015) argues that the "true" clusters depend on the purpose. In about 250 words, discuss what this means for a manager who asks, "How many types of customer do we **really** have?"

## Independent challenge

**C1.** Segment the applicants in `load("german_credit")` (real data). Choose at least four numeric columns, justify the scaling and the value of $k$, and test the stability. Do not use `default` while clustering. Then compare the default rate between the segments. Finish with half a page on fairness: which groups of people could be harmed if a bank used your segments, and what would you check?

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Describe the K-Means algorithm and explain why it always stops. *(5 marks)*

**E2.** Compare K-Means and DBSCAN on three points. For each method, give one dataset for which it is the better choice. *(6 marks)*

**E3.** "The silhouette score is 0.7, so these customer segments are correct." Critically evaluate this statement. *(5 marks)*
