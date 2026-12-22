# Case study: image classification for an online clothes shop

> **Real data.** Fashion-MNIST, published by Zalando (Xiao, Rasul and Vollgraf, 2017) with an MIT licence.

**Task:** multiclass image classification · **Learning Outcomes:** LO2, LO3, LO4, LO5

## The problem

Sellers upload thousands of photographs a day to an online clothes shop. Each one must land in the right category. Doing it by hand is slow, and sellers often choose wrongly.

## Why it matters

A customer who filters for "coats" never sees a coat that is filed under "shirts". The sale is lost and nobody notices.

## Available data

`fashion_mnist()`: grey pictures of 28 by 28 pixels in ten classes. The full set has 60,000 training and 10,000 test pictures. We use 10,000 and 2,000 to keep it quick. About 30 MB downloads on first use.

The pictures are clean, centred and on an empty background. Photographs by real sellers are not. They have hands, shadows, prices and two products in one picture.

## Features and target

- **Target:** one of ten classes.
- **Features:** 784 pixel values between 0 and 1. A CNN builds its own features from them.

## Suitable algorithms and why

- **Logistic regression on pixels:** a base that treats each pixel alone. If the shirt moves three pixels to the side, everything looks different to it.
- **Convolutional network (CNN):** uses the same small filters everywhere, so it finds a collar wherever it is.
- **Transfer learning** from a large pretrained network: usually the first choice for real photographs when labels are few.

## Implementation

Full version: [Week 10, CNN image classification](../../week-10/notebooks/02_cnn_image_classification.ipynb). For few labels, see [Week 11, transfer learning](../../week-11/notebooks/04_transfer_learning_and_automl.ipynb).

Run this from the repository folder after the [setup](../../docs/setup-guide.md), or paste it into any notebook of this repository below the setup cell.

```python
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
from dmml.datasets import FASHION_CLASSES, fashion_mnist

X_train, X_test, y_train, y_test = fashion_mnist(train=10000, test=2000)
flat = LogisticRegression(max_iter=200, tol=0.01).fit(X_train.reshape(len(X_train), -1), y_train)
print(f"logistic regression on pixels: accuracy {flat.score(X_test.reshape(len(X_test), -1), y_test):.3f}")

keras.utils.set_random_seed(42)
L = keras.layers
cnn = keras.Sequential([
    keras.Input((28, 28, 1)), L.Conv2D(32, 3, activation="relu"), L.MaxPooling2D(), L.Conv2D(64, 3, activation="relu"),
    L.MaxPooling2D(), L.Flatten(), L.Dropout(0.4), L.Dense(64, activation="relu"), L.Dense(10, activation="softmax"),
])
cnn.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.fit(X_train[..., None], y_train, epochs=5, batch_size=64, verbose=0)
predicted = cnn.predict(X_test[..., None], verbose=0).argmax(axis=1)
print(f"small CNN: accuracy {(predicted == y_test).mean():.3f}")
recall = {FASHION_CLASSES[c]: round(float((predicted[y_test == c] == c).mean()), 2) for c in range(10)}
print("recall by class:", recall)
shirt = np.bincount(predicted[y_test == 6], minlength=10)
print("true shirts were called:", {FASHION_CLASSES[c]: int(n) for c, n in enumerate(shirt) if n})
```

**Output when we ran it:**

```text
logistic regression on pixels: accuracy 0.796
small CNN: accuracy 0.853
recall by class: {'T-shirt': 0.76, 'Trouser': 0.95, 'Pullover': 0.66, 'Dress': 0.86, 'Coat': 0.74, 'Sandal': 0.92, 'Shirt': 0.79, 'Trainer': 0.96, 'Bag': 0.96, 'Ankle boot': 0.96}
true shirts were called: {'T-shirt': 12, 'Pullover': 6, 'Dress': 4, 'Coat': 17, 'Shirt': 156, 'Bag': 2}
```

## Evaluation measures

- **Accuracy** is acceptable here, because the ten classes are the same size.
- **Recall for each class** shows which products get lost.
- **The confusion matrix** shows which pairs are mixed up.
- In a real shop the classes are not equal, so use the average recall over classes (macro recall).

## Results and interpretation

The small CNN reaches about 85% and beats logistic regression (about 80%). It learned from only 10,000 pictures for five rounds, so there is room to improve. The notebooks of Week 10 go further.

The average hides the problem. Trousers, trainers, bags and boots are right in about 95% of cases. Pullovers are right in only 66%, and coats and T-shirts in about 75%. At this size, a pullover, a coat and a shirt really do look alike. More training alone may not solve this. Larger pictures or the seller's own text might.

## Limitations

- The model always answers. A picture of a cat becomes a bag or a shirt.
- Results on clean studio pictures say little about phone photographs.
- The test uses the same source as the training. New sellers and new fashions are a harder test.

## Ethical and commercial risks

- **Pictures of people.** Real product photographs may show faces and bodies. Remove them, or have clear permission.
- **Culture.** A model trained on European clothing may have no class for a daura suruwal or a gunyu cholo, and will force them into a wrong one. Sellers of traditional clothing would become invisible.
- **Commercial:** a wrong category costs one sale. The same model used to detect fake or forbidden products carries a much higher risk.

## Possible deployment

Suggest the category and let the seller confirm it with one tap. File automatically only when the model is very sure. Send the rest to a person. Store the corrections, because they are free labels. Watch the share of corrections per category every week.

## Questions to extend it

1. Accept only answers with a probability above 0.9. How many pictures remain, and how accurate are they?
2. Move every test picture three pixels to the left. How much does each model lose?
3. How would you add a new class with only 20 examples?

**Source.** Xiao, H., Rasul, K. and Vollgraf, R. (2017) 'Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms', arXiv:1708.07747.
