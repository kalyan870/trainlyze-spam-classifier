# Trainlyze Project 2: Spam Email & SMS Classifier

<!-- live-demo:start -->

[![COLAB_NOTEBOOK](https://img.shields.io/badge/COLAB_NOTEBOOK-OPEN-087F6D?style=flat-square)](https://colab.research.google.com/github/kalyan870/trainlyze-spam-classifier/blob/main/notebooks/spam_classifier.ipynb)

**Open notebook in Colab** — [Open link →](https://colab.research.google.com/github/kalyan870/trainlyze-spam-classifier/blob/main/notebooks/spam_classifier.ipynb)

For a full run, use the repository's setup instructions and dataset files.

<!-- live-demo:end -->


An educational ham/spam text classifier built with Python, Pandas, and Scikit-learn. It uses the SMS Spam Collection, the assignment-required `TfidfVectorizer(min_df=1, stop_words="english")`, and Logistic Regression. Predictions can be wrong; a ham prediction does not guarantee that a message is safe.

## Model workflow

```mermaid
flowchart LR
  D[SMS Spam Collection] --> V[Label cleanup and duplicate grouping]
  V --> S[Group-aware train/test split]
  S --> T[TF-IDF text features]
  T --> M[Logistic Regression]
  M --> E[Confusion matrix, precision, recall, F1, and PR curve]
  M --> P[Interactive message prediction]
```

## Visual results

These figures are the saved outputs from the grouped holdout evaluation.

### Confusion matrix

![Spam classifier confusion matrix](results/confusion_matrix.png)

### Precision–recall curve

![Spam classifier precision-recall curve](results/precision_recall_curve.png)

## Trainlyze requirements

Project 2 on page 4 of the Task 1 PDF calls for label encoding (ham 0, spam 1), TF-IDF with the specified parameters, Logistic Regression, and an interactive classifier for user-entered strings. Page 5 calls for an executed notebook, Accuracy, Confusion Matrix, Precision, Recall, `requirements.txt`, evaluation charts, model weights, a descriptive README, and a public GitHub repository.

## Dataset and attribution

`data/spam.csv` is a UTF-8 CSV conversion of the UCI SMS Spam Collection. It contains 5,574 rows: 4,827 ham and 747 spam. The source file contains one headerless label/message pair per line; only CSV column names and quoting were added. A balanced 40-row preview (20 ham and 20 spam) is in `data/sample/spam_sample.csv`.

Source: Tiago Almeida and José Hidalgo, [UCI SMS Spam Collection (dataset 228)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84). UCI lists the dataset as CC BY 4.0. See `data/SOURCE.txt` for attribution and conversion notes.

## Reproduce

From the repository root, create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Train, evaluate, and run the tests:

```powershell
python -m src.train
python -m src.evaluate
python -m unittest discover -s tests -v
```

Run the interactive classifier:

```powershell
python -m src.predict
```

Enter a message at the prompt and type `quit` to exit. It returns ham/spam and the model's spam probability. That score is not a guarantee that a message is malicious or safe.

Open `notebooks/01_exploratory_data_analysis.ipynb` for EDA and `notebooks/spam_classifier.ipynb` for the executed end-to-end workflow. Run the notebook from the project root (or its `notebooks/` directory). The training module downloads the official UCI archive and creates `data/spam.csv` if the file is absent.

## Method and leakage controls

The labels are mapped explicitly: `ham -> 0`, `spam -> 1`. Text cleaning trims leading/trailing whitespace and collapses whitespace runs while preserving words, punctuation, numbers, and case. The model is a Scikit-learn Pipeline containing `TfidfVectorizer(min_df=1, stop_words="english")` followed by `LogisticRegression`; the vectorizer performs its standard lowercasing and tokenization.

EDA found 403 duplicate full rows, 684 rows belonging to 281 repeated exact-message groups, and no repeated exact text with conflicting labels. Whitespace normalization reveals 289 repeated groups (703 rows affected, including 414 excess duplicate rows) and no label conflicts. To prevent identical or formatting-only variants leaking between train and test, both the holdout and training-fold cross-validation use `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, grouped by whitespace-normalized message text. No records are silently dropped. The fixed first fold has 4,459 training rows and 1,115 test rows, with zero normalized-message overlap. Cross-validation metrics are computed on training folds; final metrics are calculated once on the held-out test split.

## Measured results

Results from the fixed grouped holdout (1,115 test messages; 965 ham, 150 spam):

| Metric | Result |
| --- | ---: |
| Accuracy | 97.04% |
| Spam precision | 100.00% |
| Spam recall | 78.00% |
| Spam F1 | 87.64% |
| Average precision | 97.56% |
| Grouped CV mean F1 | 79.90% |

Confusion matrix (actual rows and predicted columns, class order ham 0 / spam 1): `[[965, 0], [33, 117]]`. The model missed 33 of 150 spam messages in this holdout and marked no ham messages as spam. Review `results/evaluation_metrics.json` and charts before using or presenting the model. These scores describe this dataset split, not real-world email or SMS performance.

## Repository layout

```text
data/spam.csv              Full attributed UCI data, in CSV format
data/sample/               Small dataset preview
notebooks/                 EDA and executed classifier notebooks
src/                       Loading, training, evaluation, prediction modules
models/                    Serialized TF-IDF and Logistic Regression pipeline
results/                   Metrics, held-out split, and evaluation charts
tests/                     Dataset, pipeline, and prediction checks
requirements.txt           Runtime dependencies
```

## Trainlyze checklist

- [x] Ham/spam labels encoded as 0/1
- [x] Required TF-IDF configuration and Logistic Regression classifier
- [x] Interactive raw-message classifier
- [x] Duplicate-aware evaluation, metrics, and confusion matrix
- [x] Executed Jupyter notebooks, dataset sample, evaluation charts, saved model, README, and requirements
- [x] Create/push this project to the public repository: https://github.com/kalyan870/trainlyze-spam-classifier
- [ ] Submit its URL through the official Trainlyze Week 1 Google Form
