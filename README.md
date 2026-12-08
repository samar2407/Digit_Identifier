# Handwritten Digit Recognition

A Python machine learning project that classifies handwritten digits (0-9) from the MNIST dataset using scikit-learn. The model is a **Decision Tree Classifier**, and the notebook also includes a Support Vector Classifier (SVC) cell for comparison. The structure follows scikit-learn's "Recognizing hand-written digits" example, adapted to load the raw MNIST files.

## Result

The Decision Tree reaches about **88% accuracy** on the 10,000-image test set.

| Metric (macro avg) | Score |
|---|---|
| Precision | 0.88 |
| Recall | 0.88 |
| F1-score | 0.88 |

Per-digit performance varies. Digit **1** is the easiest (F1 0.96) and digit **8** is the hardest (F1 0.82).

## Dataset

| File | Contents |
|---|---|
| `train-images.idx3-ubyte` | 60,000 training images |
| `train-labels.idx1-ubyte` | 60,000 training labels |
| `t10k-images.idx3-ubyte` | 10,000 test images |
| `t10k-labels.idx1-ubyte` | 10,000 test labels |

## How it works

1. **Load the data.** The files are in raw IDX format: a small header followed by uint8 pixel data. `np.fromfile` skips the header with `offset` (16 bytes for images, 8 for labels) and `.reshape(-1, 28, 28)` turns the long array into 28x28 images.
2. **Visualize.** The first 4 training images are plotted with their labels.
3. **Preprocess.** Each 28x28 image is flattened into a row of 784 features, and pixel values are scaled from 0-255 to 0-1. The result is `data` (60000, 784) for training and `data2` (10000, 784) for testing. No `train_test_split` is needed because MNIST is already split.
4. **Train.** A `DecisionTreeClassifier` is fitted on the training data.
5. **Predict.** The model predicts a digit for each of the 10,000 test images. `predicted[i]` is the guess for `test_images[i]`.
6. **Evaluate.** The notebook prints a classification report and plots a confusion matrix.
7. **Demo.** Set `index` to any value from 0 to 9999 to see a test image, its correct digit, and whether the model got it right.

## Most common mistakes

From the confusion matrix, the digits the model mixes up most often are visually similar:

| True digit | Predicted as | Times |
|---|---|---|
| 3 | 5 | 54 |
| 4 | 9 | 42 |
| 9 | 4 | 40 |
| 8 | 3 | 39 |
| 5 | 3 | 38 |
| 3 | 2 | 33 |

## SVC comparison

The notebook has a cell that trains `svm.SVC(gamma=0.001)` on the same data. It is **very slow** on all 60,000 images (often 10-30+ minutes), so it is optional. To try it quickly, train on a subset such as `data[:10000]`. Note that the SVC cell overwrites `clf` and `predicted`, so the evaluation cells afterwards report on whichever model was run last.






