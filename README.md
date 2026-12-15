# InternCircle Project 04: First Machine Learning Classifier

This project uses a scikit-learn decision tree to study Titanic survival. The notebook is written as a beginner-friendly pipeline with preparation, a train/test split, baselines, model evaluation, depth checks, feature importance, and an age-imputation comparison.

**Prediction:** Predict whether a passenger survived from their class, sex, age and fare.

## Results status

The notebook retrieves the Titanic data and confirms 891 rows. The complete-case version has 714 rows after dropping 177 rows (19.9%) with missing values. The requested model results are not included yet: execution in the authoring environment stopped because Windows Application Control blocked scikit-learn's compiled extension (`ImportError: DLL load failed while importing _cyutility`). No accuracy or confusion-matrix counts have been guessed. Run the notebook on a Python setup that allows scikit-learn to load to produce those results.

The notebook is set up to print the majority baseline and female-rule baseline next to the model's test accuracy. Its confusion matrix is arranged as `[[true negatives, false positives], [false negatives, true positives]]`: correct deaths, deaths incorrectly predicted as survival, survivors incorrectly predicted as deaths, and correct survivals. The depth chart and training-only five-fold cross-validation show how depth affects accuracy; their actual results also require a successful run. Feature importance is reported from the trained depth-4 tree.

## Limitations

The dataset is small (891 rows), and the complete-case model drops 177 rows because of missing age. The model uses only four features, a decision tree can overfit, and accuracy alone hides which mistakes it makes. The learned patterns are associations in these records, not causes of survival. Selecting tree depth by inspecting test accuracy also makes that test result somewhat optimistic.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter, and nbconvert.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook titanic_classifier.ipynb
```

## Project files

- `titanic_classifier.ipynb` — notebook and full analysis workflow.
- `titanic_classifier.html` — HTML export of the notebook source.
- `charts/` — saved notebook charts after a successful execution.
- `README.md` — project description and limitations.
- `requirements.txt` — Python dependencies.
- `.gitignore` — common generated files ignored by Git.
