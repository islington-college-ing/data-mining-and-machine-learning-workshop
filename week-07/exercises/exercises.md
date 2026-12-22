# Week 7 exercises

[Week 7 home](../README.md) · [Lecture notes](../lecture-notes.md) · Solutions: [solutions.ipynb](../solutions/solutions.ipynb)

Try each question before opening the solutions. Python questions can be done in a copy of either notebook.

## Beginner: check the ideas

**B1.** *(Numerical)* A shop has 200 receipts. Tea is on 80, biscuits are on 100, and both are on 60. For the rule Tea ⇒ Biscuits, calculate the support, confidence and lift. Say in one sentence what the lift means.

**B2.** Three rules have a lift of 0.6, 1.0 and 3.0. Explain each one to a shop manager who has never studied statistics.

**B3.** {Bread, Eggs} is not frequent. Can {Bread, Eggs, Milk} be frequent? Can {Bread} be frequent? Give the reason in each case.

**B4.** *(Python)* Load the `groceries` receipts with `baskets("groceries")`. What share of receipts contains sausage? What is the confidence of sausage ⇒ rolls/buns, and of rolls/buns ⇒ sausage? Why do they differ?

**B5.** Which of these give the same value for A ⇒ C and C ⇒ A: support, confidence, lift, leverage, conviction?

## Intermediate: use and change the code

**I1.** *(Numerical)* Five receipts: {Milk, Bread, Eggs}, {Milk, Bread}, {Milk, Eggs}, {Bread, Eggs}, {Milk, Bread, Eggs}. Run Apriori by hand with a minimum count of 3. Show every candidate. Then calculate the confidence and lift of Milk ⇒ Bread. Would you use that rule?

**I2.** *(Numerical)* For the same five receipts, draw the FP-tree with a minimum count of 2. Break ties in alphabetical order. Write down the conditional pattern base of Milk.

**I3.** *(Python)* On `nepal_baskets`, mine rules with 2% support and 40% confidence. Rank them by lift, then by conviction. Which rules are in both top tens? Why can the two rankings differ?

**I4.** *(Choosing settings, scenario)* For each case, say whether you would start with a high or low support limit, and name the main risk.
a) A petrol station with 30 products. b) An online bookshop with 200,000 titles. c) A hospital looking for pairs of medicines that are followed by a dangerous reaction.

## Advanced: analyze and evaluate

**A1.** *(Python)* In notebook 2, one shuffled copy of the data gave dozens of false rules at 0.2% support. Repeat this with 10 different shuffles at support 0.5%, 0.3% and 0.2%. Report the mean number of false rules at each level. What limit would you recommend for this shop?

**A2.** *(Python and critical evaluation)* Create 10,000 receipts. Half are from summer, when 40% of people buy ice cream and 40% buy sun cream, **independently**. Half are from winter, when both figures are 5%. Calculate the lift of ice cream ⇒ sun cream for all receipts together, and for each season alone. Explain the result, and what it means for real rules.

**A3.** *(Critical evaluation)* A vendor writes: "We found that customers who buy citrus fruit, root vegetables and milk have a 63% chance of buying other vegetables. Our system tested over 50,000 rules to find this. Put these products together and vegetable sales will rise by 63%." List four problems and one test that would settle the question.

**A4.** *(Discussion, Master's level)* A pharmacy chain in Nepal wants to mine its receipts, linked to customer phone numbers, and send offers by text message. In about 250 words, discuss the benefits, the privacy risks and the commercial risks. Suggest at least two safeguards. Refer to the difference between a rule about **products** and a prediction about a **person**.

## Independent challenge

**C1.** Association rules are not only for shops. Turn each customer in `load("telco_churn")` (IBM's fictional sample) into a "receipt", with items such as `Contract=Month-to-month` and `TechSupport=No`. Mine rules whose "then" side is only `Churn=Yes`. Check them on a held-out half. Then compare the best three rules with a shallow decision tree (Week 5). Which would you show to a manager, and why?

*There is no single correct answer. The solutions notebook gives a marking checklist.*

## Exam-style short answers

**E1.** Explain the Apriori property and how it reduces the number of itemsets that must be counted. *(5 marks)*

**E2.** Compare Apriori and FP-Growth. *(5 marks)*

**E3.** "This rule has a confidence of 80%, so it is a strong rule." Critically evaluate this statement with a numerical example. *(6 marks)*
