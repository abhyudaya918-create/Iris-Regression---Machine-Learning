# 🌸 Iris Flower Classification

A machine learning project that classifies iris flowers into one of three species using **Logistic Regression**. It started as a class assignment (a script that trains and evaluates the model) and was then turned into an interactive **Streamlit dashboard**.

## 📁 Files

| File | Description |
|------|-------------|
| `Regression_Analysis.py` | The original class script. Loads the data, plots it, trains a Logistic Regression model, prints the evaluation, and predicts a new sample. |
| `Iris_Regression_Dashboard.py` | The Streamlit dashboard built from the same analysis, with four interactive pages. |

## 📊 About the dataset

The [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris) (Ronald Fisher, 1936) has 150 flowers, 50 from each of three species:

- *Iris setosa*
- *Iris versicolor*
- *Iris virginica*

Each flower has four measurements (in cm): sepal length, sepal width, petal length and petal width.

The data is loaded from the UCI Machine Learning Repository. In the dashboard, if that link can't be reached, it falls back to the copy built into scikit-learn.

## 🧠 The model

- **Algorithm:** Logistic Regression (scikit-learn)
- **Features:** sepal length, sepal width, petal length, petal width
- **Target:** species
- **Train/test split:** 80% / 20% with `random_state=42` (adjustable in the dashboard)

With the default settings, the model gets 100% accuracy on the test set. The iris dataset is small and the species are easy to separate, so this is expected.

## 🖥️ The Streamlit dashboard

Navigation is a row of buttons at the top. The model settings (test set size, random state, max iterations) are in the sidebar, and the model retrains when you change them.

1. **🏠 Overview** – dataset description, key numbers (samples, features, species, accuracy), a data preview and a species count chart.
2. **🔍 Explore Dataset** – filter by species, then switch between tabs for the data table (with CSV download), summary statistics, a scatter plot with selectable axes, histograms and box plots, and a correlation heatmap.
3. **🌼 Predict Flower** – set the four measurements with sliders (or start from an example) to get the predicted species, a confidence score, a probability chart, and a plot showing where your flower sits among the real data.
4. **📊 Model Evaluation** – accuracy, confusion matrix, classification report, feature importance and the test set predictions, each with a plain-English explanation of what it means.

## 🚀 How to run

### 1. Install the requirements

```bash
python3 -m pip install streamlit scikit-learn pandas matplotlib
```

### 2. Run the original script

```bash
python3 Regression_Analysis.py
```

This prints the data summary, shows a scatter plot, and prints the accuracy, classification report, confusion matrix and a prediction for a new sample.

### 3. Run the dashboard

```bash
python3 -m streamlit run Iris_Regression_Dashboard.py
```

The app opens in your browser, usually at `http://localhost:8501`.

> **Tip:** on a Mac, use `python3` instead of `python`. If you get an "externally-managed-environment" error when installing, create a virtual environment first:
> ```bash
> python3 -m venv venv
> source venv/bin/activate
> pip install streamlit scikit-learn pandas matplotlib
> ```

### Optional: dark theme config

The dashboard already sets its own colors. To make Streamlit's built-in menus match too, create a `.streamlit/config.toml` file next to the script:

```toml
[theme]
base = "dark"
primaryColor = "#9B8CFF"
backgroundColor = "#0F1226"
secondaryBackgroundColor = "#1C2040"
textColor = "#EDEBFF"
```

## 🛠️ Built with

- [Python](https://www.python.org/)
- [pandas](https://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/)
- [matplotlib](https://matplotlib.org/)
- [Streamlit](https://streamlit.io/)

## 📚 What I learned

- Loading and exploring a dataset with pandas
- Visualizing data with matplotlib
- Training and evaluating a classification model with scikit-learn
- Reading a confusion matrix, precision, recall and F1-score
- Turning a script into an interactive web app with Streamlit
