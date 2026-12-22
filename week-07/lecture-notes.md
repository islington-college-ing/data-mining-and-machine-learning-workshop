# Week 7 lecture notes: Association rule mining

[Week 7 home](README.md) · [Workshop guide](workshop-guide.md) · [Exercises](exercises/exercises.md)

**Contents:** [Objectives](#1-learning-objectives) · [Theory](#5-theoretical-explanation) · [Mathematics](#6-mathematical-foundations) · [Worked examples](#8-step-by-step-numerical-examples) · [Case study](#13-real-world-case-study-one-month-of-supermarket-receipts) · [Critical discussion](#19-critical-discussion) · [Self-assessment](#22-self-assessment-questions)

## 1. Learning objectives

By the end of this week you should be able to:

- Explain market basket analysis, itemsets and association rules. (LO1, LO3)
- Calculate support, confidence, lift, leverage and conviction by hand, and say what each one hides. (LO4)
- Run Apriori by hand, and draw an FP-tree. (LO3)
- Compare Apriori and FP-Growth on speed, memory and results. (LO4)
- Choose limits, remove redundant rules, and test whether rules hold on new data. (LO4)
- Turn rules into a business suggestion with its risks. (LO6)

## 2. Introduction

A till prints thousands of receipts. Each one is a small list of things that somebody chose to buy together. **Market basket analysis** looks for products that appear together more often than chance would explain.

The result is a list of **association rules**, such as "receipts with beef often also have root vegetables". There is no target column and nothing to predict in advance. So this is unsupervised learning, like clustering. The difference is that clustering groups **rows** and association mining links **columns**.

## 3. Why the topic matters

- **It is useful quickly.** Shop layout, bundles, stock planning and "customers also bought" lists can all start here.
- **It is readable.** A manager can understand a rule without any training.
- **It works beyond shops.** The same method finds symptoms that appear together, pages visited in one session, or faults logged on the same day.
- **It teaches caution.** When a computer tests millions of combinations, some will look impressive by luck. That lesson applies to all of data mining.

## 4. Key terminology

| Term | Plain meaning | Example |
|---|---|---|
| **Transaction** | One receipt, or one visit | {Rice, Lentils, Oil} |
| **Item** | One product | Rice |
| **Itemset** | A set of products | {Rice, Lentils} |
| **Support** | Share of all receipts that contain the itemset | 3 of 5 receipts = 0.6 |
| **Frequent itemset** | An itemset whose support reaches your limit | Support of 0.4 or more |
| **Rule** $A \Rightarrow C$ | "If $A$ is on the receipt, $C$ often is too" | Lentils ⇒ Oil |
| **Antecedent / consequent** | The "if" part / the "then" part | Lentils / Oil |
| **Confidence** | How often "then" is right when "if" is true | 0.75 |
| **Lift** | Confidence compared with the usual rate of "then" | 1.25 |
| **Candidate** | An itemset that Apriori still has to count | {Rice, Oil} |
| **FP-tree** | A tree that stores receipts and shares common beginnings | Section 8, example 3 |

## 5. Theoretical explanation

### 5.1 Why not count everything?

With $d$ products there are $2^d - 1$ possible itemsets. Four products give 15. The groceries data has 169 products, which gives more itemsets than there are atoms on Earth. We need a way to skip nearly all of them.

### 5.2 The Apriori property

> **Every part of a frequent itemset is frequent. So if a set is rare, every larger set that contains it is rare too.**

**Analogy.** If hardly anyone in a college plays the sitar, then hardly anyone plays the sitar **and** football. You can stop asking about sitar combinations.

![A lattice of 15 itemsets, showing which are frequent, which were counted but rare, and which were never counted](visualizations/itemset_lattice.png)

*From [notebook 1](notebooks/01_apriori_and_fp_growth.ipynb). Lentils with tea (LT) and oil with tea (OT) are rare. So everything below them is grey, and Apriori never counts it.*

### 5.3 Apriori

**Plain language.** Count single products and keep the common ones. Join them into pairs, count those, and keep the common ones. Go on to triples, and so on. Before counting a set, check that all its parts were kept. If one was not, throw the set away (**pruning**).

On the groceries data at 1% support there are 790,244 possible triples. Apriori counted **576**.

### 5.4 FP-Growth

Apriori has two costs: long lists of candidates, and one full reading of the data for each size. **FP-Growth** (frequent pattern growth; Han, Pei and Yin, 2000) avoids both.

**Plain language.** Count the products. Sort each receipt from the most common product to the least common. Store the receipts in a tree, where receipts that begin the same way share a branch. Then, for each product, walk up from its nodes to see what it was bought with. That small list is a new, shorter dataset, so repeat the method on it.

**Analogy.** A phone directory does not print "Kathmandu" beside each number. It prints it once and lists the numbers below. An FP-tree does the same for common products.

![FP-tree of five receipts with lentils and rice near the root](visualizations/fp_tree.png)

Both algorithms give **exactly the same itemsets**. In notebook 1, our two versions and the two in mlxtend all found the same 122 itemsets at 2% support.

### 5.5 From itemsets to rules

Take each frequent itemset, split it into an "if" part and a "then" part in every possible way, and keep the rules that pass a confidence limit. No more reading of the data is needed, because all the counts are already known.

### 5.6 Too many rules

At 0.5% support, the groceries data gives 586 rules. Most should not be read by anyone.

- **Obvious rules.** Whole milk is on 26% of receipts, so it appears to "follow" from almost anything. Lift removes these.
- **Redundant rules.** If {butter} ⇒ milk is known, then {butter, bread} ⇒ milk is only worth keeping if it is clearly better. This cut our list from 575 single-result rules to 476.
- **Spurious rules.** Some patterns are luck, and some have a hidden common cause, such as the season. Section 19 returns to this.

## 6. Mathematical foundations

Think of a random receipt. Let $P(A)$ be the probability that it contains every item in $A$.

$$\text{support}(A) = P(A) = \frac{\text{receipts containing } A}{n}$$

- $n$ is the number of receipts.

$$\text{confidence}(A \Rightarrow C) = P(C \mid A) = \frac{\text{support}(A \cup C)}{\text{support}(A)}$$

- $A \cup C$ is the itemset with all items of both parts. The receipt must contain them all.
- $P(C \mid A)$ is read "the probability of $C$, given $A$".

If $A$ and $C$ had nothing to do with each other (**independence**), then $P(A \text{ and } C) = P(A)P(C)$. Lift compares what we see with that:

$$\text{lift}(A \Rightarrow C) = \frac{P(A \text{ and } C)}{P(A)\,P(C)} = \frac{\text{confidence}(A \Rightarrow C)}{\text{support}(C)}$$

- Lift above 1: together more than chance. Equal to 1: no link. Below 1: together less than chance.

**Why the Apriori property holds.** Every receipt that contains $\{a, b, c\}$ also contains $\{a, b\}$. So the count of the larger set can never be higher: $\text{support}(X \cup Y) \le \text{support}(X)$. This is called **anti-monotonicity**. Confidence and lift do **not** have this property, which is why the search uses support.

**How certain is a rule?** Suppose $A$ is on $a$ receipts and $C$ is on $c$ receipts out of $n$. If there were no link, the joint count would follow a known distribution (the hypergeometric, used in **Fisher's exact test**). A small probability says that luck is a poor explanation. With $m$ rules tested, the **Bonferroni correction** asks for a probability below $0.05/m$ instead of $0.05$.

## 7. Important formulas

| Formula | What it calculates | When to use it |
|---|---|---|
| $\text{support} = \frac{n_{AC}}{n}$ | How common the whole pattern is | First filter, and to judge size of effect |
| $\text{confidence} = \frac{n_{AC}}{n_A}$ | How often the rule is right | When you will act on "if" |
| $\text{lift} = \frac{\text{confidence}}{\text{support}(C)}$ | Strength against the usual rate | Always beside confidence |
| $\text{leverage} = \text{support}(A \cup C) - \text{support}(A)\,\text{support}(C)$ | Extra share of receipts beyond chance | To find links that touch many receipts |
| $\text{conviction} = \frac{1-\text{support}(C)}{1-\text{confidence}}$ | How much less often the rule fails than it would by chance | When you want rules that rarely fail |

$n$ is the number of all receipts, $n_A$ the number with $A$, and $n_{AC}$ the number with both.

**Reading them on one rule.** In the toy shop, Lentils ⇒ Oil has support 0.6, confidence 0.75, lift 1.25, leverage 0.12 and conviction 1.6. So lentils and oil are together on 60% of receipts. A lentil buyer takes oil 75% of the time, which is 1.25 times the usual rate. That is 12 more receipts in every 100 than chance would give. If the two were unrelated, the rule would be wrong 1.6 times as often as it is.

| Measure | Same for $A \Rightarrow C$ and $C \Rightarrow A$? | Range | No link |
|---|:-:|---|---:|
| Support | Yes | 0 to 1 | |
| Confidence | No | 0 to 1 | equals support of $C$ |
| Lift | Yes | 0 upwards | 1 |
| Leverage | Yes | -0.25 to 0.25 | 0 |
| Conviction | No | 0 to infinity | 1 |

Conviction comes from Brin et al. (1997). Tan, Kumar and Srivastava (2004) compared 21 measures and found that they often disagree, so there is no single best one.

## 8. Step-by-step numerical examples

All examples use the same five receipts. The limit is a count of **2** (support 0.4).

| Receipt | Items |
|---:|---|
| 1 | Rice, Lentils, Oil |
| 2 | Rice, Lentils, Oil, Tea |
| 3 | Rice, Lentils |
| 4 | Rice, Tea |
| 5 | Lentils, Oil |

### Example 1: Apriori

**Size 1.** Rice 4, Lentils 4, Oil 3, Tea 2. All reach 2, so keep all.

**Size 2.** Join them into six pairs and count.

| Pair | Receipts | Count | Keep? |
|---|---|---:|:-:|
| Rice, Lentils | 1, 2, 3 | 3 | Yes |
| Rice, Oil | 1, 2 | 2 | Yes |
| Rice, Tea | 2, 4 | 2 | Yes |
| Lentils, Oil | 1, 2, 5 | 3 | Yes |
| Lentils, Tea | 2 | 1 | No |
| Oil, Tea | 2 | 1 | No |

**Size 3.** Join the kept pairs, then check every part.

| Candidate | Parts | Decision |
|---|---|---|
| Rice, Lentils, Oil | all three pairs kept | Count it: receipts 1 and 2, so 2. Keep. |
| Rice, Lentils, Tea | {Lentils, Tea} was dropped | Prune, no counting |
| Rice, Oil, Tea | {Oil, Tea} was dropped | Prune, no counting |

**Size 4.** Only one triple is left, so there is nothing to join. Stop.

**Result.** Nine frequent itemsets: four singles, four pairs and one triple. We counted 11 sets instead of 15.

### Example 2: confidence, lift and conviction

**Lentils ⇒ Oil.** Both are on 3 receipts, lentils on 4, oil on 3.

- Support: $3/5 = 0.6$. Confidence: $3/4 = 0.75$.
- Lift: $0.75 / (3/5) = 0.75/0.6 = 1.25$.
- Leverage: $0.6 - 0.8 \times 0.6 = 0.12$.
- Conviction: $(1 - 0.6)/(1 - 0.75) = 0.4/0.25 = 1.6$.

**Oil ⇒ Lentils.** Confidence is $3/3 = 1$. Conviction divides by $1 - 1 = 0$, so it is infinite. The rule never failed here. With only three receipts, that proves very little.

**Rice ⇒ Lentils.** Both are on 3 receipts, rice on 4, lentils on 4.

- Confidence: $3/4 = 0.75$, the same as the first rule.
- Lift: $0.75/0.8 = 0.94$. Conviction: $(1-0.8)/(1-0.75) = 0.8$.

**Interpretation.** Two rules have the same confidence and opposite meanings. Rice buyers take lentils slightly **less** often than shoppers in general.

### Example 3: the FP-tree

**Step 1.** Count and order: Lentils 4, Rice 4, Oil 3, Tea 2. We break the tie by alphabet.

**Step 2.** Sort each receipt: (Lentils, Rice, Oil), (Lentils, Rice, Oil, Tea), (Lentils, Rice), (Rice, Tea), (Lentils, Oil).

**Step 3.** Insert them one by one. Add 1 to each node on the path, and make a new node when needed.

```text
root
├── Lentils: 4
│   ├── Rice: 3
│   │   └── Oil: 2
│   │       └── Tea: 1
│   └── Oil: 1
└── Rice: 1
    └── Tea: 1
```

**Step 4.** Mine oil. Its nodes have the paths (Lentils, Rice) with count 2 and (Lentils) with count 1. This is the **conditional pattern base** of oil.

- Lentils appear $2 + 1 = 3$ times and rice 2 times. So {Lentils, Oil} has count 3 and {Rice, Oil} has count 2.
- In the smaller tree, rice comes with lentils 2 times. So {Lentils, Rice, Oil} has count 2.

**Interpretation.** These are the same counts as in example 1. No candidate list was made.

## 9. Algorithm explanation

| | Apriori | FP-Growth |
|---|---|---|
| **Steps** | 1. Count singles. 2. Join the kept sets. 3. Prune. 4. Count. 5. Repeat until nothing is left. | 1. Count singles. 2. Build the tree. 3. For each item, collect its paths. 4. Build a smaller tree. 5. Repeat. |
| **Reads the data** | Once for each size | Twice |
| **Use when** | You need to explain it, the data is small, or support is high | Support is low, or the data is large |
| **Avoid when** | Support is low and there are many products | The tree would not fit in memory |

### Comparison on measured results

From [notebook 1](notebooks/01_apriori_and_fp_growth.ipynb), sections 6 and 7: 9,835 real grocery receipts and 169 products. The times are seconds on our machine, and yours will differ.

| Criterion | Apriori | FP-Growth |
|---|---|---|
| **Correctness** (instead of accuracy) | Exact | Exact, identical results |
| **Precision and recall of rules** | Do not depend on the algorithm. They depend on your limits: see the held-out test in section 13. | Same |
| **Time at 5% support** | 0.20 ours, 0.009 mlxtend | 0.14 ours, 0.041 mlxtend |
| **Time at 1% support** | 1.7 ours, 0.073 mlxtend | 0.17 ours, 0.077 mlxtend |
| **Time at 0.5% support** | 6.3 ours, 0.22 mlxtend | 0.33 ours, 0.21 mlxtend |
| **Time at 0.2% support** | not run (ours), 0.66 mlxtend | 0.41 ours, 0.44 mlxtend |
| **Interpretability of the method** | High | Medium |
| **Interpretability of the rules** | High | High, the same rules |
| **Computational requirements** | Time for candidates, many readings of the data | Memory for the tree |
| **Scalability** | Falls quickly as support falls | Better at low support |
| **Main limitation** | Too many candidates | Harder to code and to split over machines |
| **Suits** | Teaching, small shops, few products | Large shops, low support limits |

![Seconds and number of itemsets as minimum support falls, on log scales](visualizations/timing_by_support.png)

*The mlxtend Apriori wins at high support because it uses fast matrix operations. As support falls, its line rises more steeply and crosses the FP-Growth lines. Good code can hide a slower algorithm for a while.*

## 10. Algorithm pseudocode

```text
APRIORI(receipts, minimum count)
    F[1] <- single items that reach the minimum count
    k <- 1
    while F[k] is not empty
        candidates <- join pairs of sets in F[k] that differ in one item
        remove a candidate if any of its k-item subsets is not in F[k]
        count the remaining candidates in all receipts
        F[k+1] <- candidates that reach the minimum count
        k <- k + 1
    return all sets in F[1], F[2], ...

FP-GROWTH(receipts, minimum count, suffix = {})
    count the items and drop the rare ones
    build a tree: insert each receipt with its items sorted from common to rare
    for each item i in the tree
        output suffix + {i} with its count
        base <- the path above each node of i, with that node's count
        if base is not empty: FP-GROWTH(base, minimum count, suffix + {i})

RULES(frequent itemsets, minimum confidence)
    for each itemset S and each split of S into A and C
        if support(S) / support(A) >= minimum confidence: output A => C
```

## 11. Python implementation

```python
from itertools import combinations


def apriori(receipts, need):
    receipts = [frozenset(r) for r in receipts]
    level = {frozenset([i]) for r in receipts for i in r}
    found, size = {}, 1
    while level:
        counts = {c: sum(c <= r for r in receipts) for c in level}
        kept = {c: n for c, n in counts.items() if n >= need}
        found.update(kept)
        size += 1
        joined = {a | b for a, b in combinations(kept, 2) if len(a | b) == size}
        level = {c for c in joined if all(frozenset(s) in kept for s in combinations(c, size - 1))}
    return found


toy = [["Rice", "Lentils", "Oil"], ["Rice", "Lentils", "Oil", "Tea"], ["Rice", "Lentils"], ["Rice", "Tea"], ["Lentils", "Oil"]]
print(len(apriori(toy, need=2)))  # 9
```

With the mlxtend library:

```python
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

encoder = TransactionEncoder()
table = pd.DataFrame(encoder.fit_transform(toy), columns=encoder.columns_)
itemsets = fpgrowth(table, min_support=0.4, use_colnames=True)
rules = association_rules(itemsets, metric="lift", min_threshold=1.0)
```

## 12. Visual illustrations

![Rules plotted by support, confidence and lift, beside a heat map of lift for ten common products](visualizations/groceries_rules.png)

*Real receipts. Left: each dot is a rule. The highest lifts have low support, so they are the least certain. Right: soda and whole milk have a lift just below 1, so they are bought together slightly less than chance.*

![Network of 24 grocery products linked by lift, with vegetables, yogurt and fruit in the centre](visualizations/product_network.png)

*A product network. A line means support of at least 1% and lift of at least 1.8. Raeder and Chawla (2011) propose reading baskets as networks, because groups are easier to use than long lists of rules.*

## 13. Real-world case study: one month of supermarket receipts

The full work is in [notebook 2](notebooks/02_market_basket_analysis.ipynb).

| Step | Answer |
|---|---|
| **Problem** | Which products should share a display, and can receipts help to suggest a product? |
| **Data** | 9,835 **real** receipts from a grocery outlet, 30 days, 169 product groups |
| **Method** | FP-Growth, support 0.5%, confidence 25%, lift 1.5 |
| **Useful finding** | Root vegetables ⇒ other vegetables: support 4.7%, confidence 0.43, lift 2.2 |
| **Do the rules hold?** | Mined on one half, measured on the other. See the table below. |
| **Do they help to recommend?** | One product was hidden from each new receipt. Three suggestions from rules hit it 19.2% of the time. Suggesting the three most popular products hit it 18.1% of the time. |
| **Business advice** | Test one "soup and roast" display in a few shops. Do not buy a recommendation system on this evidence. |
| **Commercial risk** | A discount on products that people buy together anyway gives money away |
| **Ethical risk** | Low here, because the receipts have no names. It rises sharply with loyalty cards. |

**Held-out test**

| Minimum support | Rules | Rules in shuffled data | Median lift, mined half | Median lift, new half | Pass Bonferroni on new half |
|---:|---:|---:|---:|---:|---:|
| 1% | 146 | 0 | 1.91 | 1.88 | 90% |
| 0.5% | 686 | 0 | 2.20 | 2.07 | 62% |
| 0.2% | 5,251 | 80 | 2.77 | 2.35 | 17% |

![Lift on the mined half against lift on new receipts, for three support limits](visualizations/holdout_lift.png)

*Dots on the dashed line kept their lift. At low support most dots fall below it. Part of their lift was luck.*

**A contrast.** On the **synthetic** Nepal receipts, the rules hit the hidden product 64.4% of the time, against 28.6% for the most popular products. That data was built from planted shopping trips, and the network recovers those groups. Real baskets are not so tidy. A method that shines on synthetic data can add almost nothing in practice.

![Product network of the synthetic Nepal shop with seven separate groups](visualizations/nepal_network.png)

*Synthetic data. The planted shopping trips come back as separate groups.*

## 14. Dataset explanation

| Dataset | Kind | Rows | Used for |
|---|---|---:|---|
| `groceries` | **Real** (Hahsler, Hornik and Reutterer, 2006) | 9,835 receipts | Timing, rules, held-out test |
| `nepal_baskets` | **Synthetic** | 3,000 receipts | Checking that planted groups are found |
| Toy shop | **Invented** | 5 receipts | Working by hand |

The product names in `groceries` are groups such as "other vegetables", not single products. Quantities, prices, dates and customers are not included. Sources and licences are in the [dataset catalogue](../docs/dataset-catalog.md).

## 15. Practical exercises

Follow the [workshop guide](workshop-guide.md) in class, then work through the [exercises](exercises/exercises.md).

## 16. Expected learning outcomes

After the workshop you should be able to run Apriori on paper, explain an FP-tree to a classmate, and hand a manager a short list of tested rules with one action, one number and one doubt.

## 17. Common mistakes

| Mistake | Why it is a problem | What to do instead |
|---|---|---|
| Ranking by confidence alone | Common products "follow" from everything | Show lift beside it |
| Reading $\Rightarrow$ as "causes" | A rule shows only what appears together | Say "goes with", and test actions |
| Very low support with no check | Chance rules | Hold out receipts, or shuffle and compare |
| Reporting the lift from the mined data | It is too high, because the rule was chosen for it | Report the lift on new data |
| Saying FP-Growth is more accurate | Results are identical | Compare time and memory |
| Presenting 500 rules | Nobody reads them | Remove redundant rules and show ten |

## 18. Limitations

- **Quantity, price and order are ignored.** One egg and thirty eggs look the same, and so do a Rs 10 and a Rs 10,000 product.
- **One support limit for all products** hides rare but valuable ones, such as jewellery.
- **Only presence is used.** "Bought tea but not sugar" needs extra work.
- **Numeric columns must be cut into bands**, and the bands change the rules.
- **Rules get old.** Seasons, festivals and prices change what people buy.

## 19. Critical discussion

**Thousands of tests, a few lucky winners.** Webb (2007) showed that standard rule miners find many rules even in random data, and that most rules from real data failed strict statistical tests. He recommends controlling the risk of **any** false rule, either with a corrected significance level or by testing on held-out data. Our own table agrees in part. At 0.2% support, shuffled data gave 80 rules that cannot be real. But note the opposite error too. Only 17% of those rules passed Bonferroni on new receipts, while about 89% still had a lift above 1.5. Many real rules fail simply because they rest on ten receipts. A strict test avoids false rules at the price of missing true ones. A shop and a hospital should not choose the same balance.

**True, and still misleading.** A held-out test removes luck. It does not remove a **common cause**. In exercise A2, ice cream and sun cream have a lift of about 1.6 over the year, but about 1 within each season. The season sells both. A rule can be real, stable and significant, and acting on it can still do nothing. Only an experiment settles that.

**Which measure is a choice of values.** Lift favours rare products, leverage favours common ones, and conviction favours rules that seldom fail. Tan, Kumar and Srivastava (2004) show that the right measure depends on the application. If a report uses one measure, ask what the others say.

**Data quality.** Receipts miss what customers did not find on the shelf. An out-of-stock product has no rules. Broad product groups create broad rules. And the shop's present layout shapes the data: things on one shelf are bought together **because** they are on one shelf.

**Privacy and fairness.** A rule about products needs no names. Linked to a loyalty card or phone number, the same rule becomes a guess about a person: pregnancy, illness, religion or alcohol use. The person never told the shop. Safer practice is to mine without identifiers, leave out sensitive products, and give people a choice.

*For discussion:* a supermarket finds that people who buy certain medicines also buy more sweets. Would you put the two together? Who gains, and who is harmed?

## 20. Summary

- Association rules link products that appear together more than chance.
- Support measures how common, confidence how reliable, and lift how surprising. Always read them together.
- Apriori prunes with one idea: a set with a rare part must be rare.
- FP-Growth stores receipts in a tree and needs no candidates. Its results are the same as Apriori's.
- Low support gives many rules, more of them false. Test rules on data that did not choose them.
- A rule is a question for an experiment, not proof that an action will work.

## 21. Further reading

- Zaki and Meira (2020), chapters 8 (itemset mining), 9 (summarizing itemsets) and 12 (pattern and rule assessment). **[Core]**
- Agrawal, R. and Srikant, R. (1994) 'Fast algorithms for mining association rules', *Proceedings of the 20th International Conference on Very Large Data Bases*, pp. 487-499.
- Han, J., Pei, J. and Yin, Y. (2000) 'Mining frequent patterns without candidate generation', *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, pp. 1-12.
- Brin, S., Motwani, R., Ullman, J. D. and Tsur, S. (1997) 'Dynamic itemset counting and implication rules for market basket data', *Proceedings of the 1997 ACM SIGMOD International Conference on Management of Data*, pp. 255-264.
- Tan, P.-N., Kumar, V. and Srivastava, J. (2004) 'Selecting the right objective measure for association analysis', *Information Systems*, 29(4), pp. 293-313.
- Webb, G. I. (2007) 'Discovering significant patterns', *Machine Learning*, 68(1), pp. 1-33.
- Raeder, T. and Chawla, N. V. (2011) 'Market basket analysis with networks', *Social Network Analysis and Mining*, 1, pp. 97-113.
- Hahsler, M., Hornik, K. and Reutterer, T. (2006) 'Implications of probabilistic data modeling for mining association rules', in *From Data and Information Analysis to Knowledge Engineering*. Berlin: Springer, pp. 598-605.

Full details are in [references](../docs/references.md).

## 22. Self-assessment questions

1. A rule has confidence 0.9 and lift 1.0. Is it useful?
2. Why can Apriori prune with support but not with confidence?
3. {A, B, C} has support 0.1. What can you say about the support of {A, B}?
4. Two students use Apriori and FP-Growth with the same limits and get different itemsets. What do you conclude?
5. Why is lift usually lower on new data than on the data used for mining?
6. A rule has a lift of 12 and a support count of 4. What would you do?
7. Name one rule that could be true for all receipts and false within every branch of a shop. What could cause it?

<details>
<summary>Check your answers</summary>

1. No. A lift of 1 means the "then" item is just as common without the "if". It is on 90% of all receipts.
2. Support can only fall when a set grows, so a rare set rules out all larger ones. Confidence can rise or fall when an item is added.
3. It is at least 0.1, because every receipt with all three also has A and B.
4. One of them has a mistake, for example in the limit or in how the data was prepared. The two algorithms give identical results.
5. The rules were picked because their lift was high in the mined data. Part of that was luck, and luck does not repeat.
6. Do not act on it. Check it on new receipts, and look for more data. Four receipts could easily be chance.
7. For example, umbrellas and hot drinks. Both could sell well in a rainy hill branch and poorly in a dry one. Over all branches they go together, but within each branch there is no link. The branch, or its weather, is the common cause.

</details>
