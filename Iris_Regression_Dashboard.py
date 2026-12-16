import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABELS = {
    "sepal_length": "Sepal Length (cm)",
    "sepal_width": "Sepal Width (cm)",
    "petal_length": "Petal Length (cm)",
    "petal_width": "Petal Width (cm)",
}
COLORS = {
    "Iris-setosa": "#FF7A8A",
    "Iris-versicolor": "#2DD4BF",
    "Iris-virginica": "#9B8CFF",
}
EMOJI = {"Iris-setosa": "🌸", "Iris-versicolor": "🌺", "Iris-virginica": "💜"}
UCI_URL = "http://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

st.set_page_config(page_title="Iris Dashboard", page_icon="🌸", layout="wide")

# ----------------------------------------------------------------- styling
# Dark, softer theme. Every text colour is set explicitly so it is readable
# no matter whether Streamlit itself is in light or dark mode.
plt.rcParams.update({
    "figure.facecolor": "#1C2040",
    "axes.facecolor": "#232850",
    "axes.edgecolor": "#4A4F8A",
    "axes.labelcolor": "#EDEBFF",
    "axes.titlecolor": "#FFFFFF",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#EDEBFF",
    "xtick.color": "#CFCBEF",
    "ytick.color": "#CFCBEF",
    "grid.color": "#3A3F78",
    "legend.frameon": False,
    "legend.labelcolor": "#EDEBFF",
    "savefig.facecolor": "#1C2040",
})

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
html, body, .stApp, button, input, textarea { font-family: 'Poppins', sans-serif !important; }

/* page background + base text */
.stApp { background: linear-gradient(160deg, #0F1226 0%, #181342 55%, #10283A 100%); background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem; max-width: 1200px; }
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stMarkdownContainer"] em { color: #EDEBFF; }
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * { color: #CFCBEF !important; opacity: 1 !important; }
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] * { color: #EDEBFF !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #FFFFFF !important; font-weight: 700 !important; }
.stApp h1 { font-size: 2rem !important; }

/* hero banner */
.hero {
    background: linear-gradient(120deg, #5B3FD1 0%, #A23B8C 55%, #D9663A 100%);
    border-radius: 22px; padding: 1.5rem 2rem; margin-bottom: 1rem;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45);
}
.hero h1 { margin: 0; padding: 0; font-size: 2rem; font-weight: 800; color: #FFFFFF !important; }
.hero p  { margin: 0.3rem 0 0 0; font-size: 1rem; color: #FFFFFF !important; opacity: 0.92; }

/* top navigation pills */
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] { gap: 0.6rem; flex-wrap: wrap; }
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] label {
    background: #1C2040; border: 2px solid #3A3F78; border-radius: 999px;
    padding: 0.5rem 1.3rem; cursor: pointer; transition: all 0.2s ease;
}
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child,
.st-key-nav div[data-baseweb="radio"] > div:first-child { display: none !important; }
.st-key-nav div[data-testid="stRadio"] label p { color: #EDEBFF !important; font-weight: 600; font-size: 1rem; }
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] label:hover {
    transform: translateY(-3px); border-color: #9B8CFF; box-shadow: 0 8px 18px rgba(155, 140, 255, 0.30);
}
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #6E4FE0, #C2417A); border-color: transparent;
    box-shadow: 0 8px 20px rgba(194, 65, 122, 0.40);
}
.st-key-nav div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) p { color: #FFFFFF !important; }

/* metric cards */
div[data-testid="stMetric"] {
    background: #1C2040; border-radius: 18px; padding: 1rem 1.2rem;
    border-left: 7px solid #9B8CFF; box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    transition: transform 0.2s ease;
}
div[data-testid="stMetric"]:hover { transform: translateY(-4px); }
div[data-testid="column"]:nth-child(2) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(2) div[data-testid="stMetric"] { border-left-color: #FF7A8A; }
div[data-testid="column"]:nth-child(3) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(3) div[data-testid="stMetric"] { border-left-color: #2DD4BF; }
div[data-testid="column"]:nth-child(4) div[data-testid="stMetric"],
div[data-testid="stColumn"]:nth-child(4) div[data-testid="stMetric"] { border-left-color: #FFC857; }
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * { color: #B8B4D9 !important; }
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * { color: #FFFFFF !important; font-weight: 800; }

/* tabs */
div[data-baseweb="tab-list"] { gap: 6px; }
button[data-baseweb="tab"] { background: #1C2040; border-radius: 12px 12px 0 0; padding: 0.5rem 1.1rem; }
button[data-baseweb="tab"] p { color: #CFCBEF !important; font-weight: 600; }
button[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(90deg, #6E4FE0, #1FA89A); }
button[data-baseweb="tab"][aria-selected="true"] p { color: #FFFFFF !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(90deg, #C2417A, #D9663A); border: none; border-radius: 999px;
    padding: 0.5rem 1.4rem; box-shadow: 0 6px 16px rgba(0, 0, 0, 0.4); transition: all 0.2s ease;
}
.stButton > button *, .stDownloadButton > button * { color: #FFFFFF !important; font-weight: 600; }
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-2px); }

/* select boxes / multiselect / inputs */
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background: #1C2040 !important; border-color: #3A3F78 !important; }
div[data-baseweb="select"] *, div[data-baseweb="input"] input { color: #EDEBFF !important; }
div[data-baseweb="select"] svg { fill: #CFCBEF !important; }
span[data-baseweb="tag"] { background: #6E4FE0 !important; }
span[data-baseweb="tag"] * { color: #FFFFFF !important; }
div[data-baseweb="popover"] ul, div[data-baseweb="popover"] div[role="listbox"] { background: #1C2040 !important; }
div[data-baseweb="popover"] li, div[data-baseweb="popover"] li * { color: #EDEBFF !important; background: transparent; }
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li[aria-selected="true"] { background: #3A3F78 !important; }

/* sliders, checkbox, radio (non-nav) */
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"],
div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] { color: #EDEBFF !important; }
div[data-testid="stCheckbox"] p, div[data-testid="stRadio"] p { color: #EDEBFF; }

/* expander */
details { background: #1C2040; border-radius: 14px; border: 1px solid #3A3F78; }
details summary, details summary * { color: #EDEBFF !important; }

/* alerts */
div[data-testid="stAlert"] { border-radius: 14px; }

/* tables + charts */
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35); }
div[data-testid="stImage"] img, div[data-testid="stImageContainer"] img { border-radius: 16px; box-shadow: 0 8px 22px rgba(0, 0, 0, 0.4); }

/* sidebar */
section[data-testid="stSidebar"] { background: #141836; border-right: 1px solid #2B3060; }
section[data-testid="stSidebar"] * { color: #EDEBFF; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #EDEBFF !important; }

/* prediction card */
.pred-card { border-radius: 22px; padding: 1.4rem; text-align: center; box-shadow: 0 10px 26px rgba(0, 0, 0, 0.45); }
.pred-card .emoji { font-size: 3rem; }
.pred-card .name { font-size: 1.6rem; font-weight: 800; color: #FFFFFF !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data/model
@st.cache_data
def load_data():
    """Load the iris data from UCI (as in class); fall back to scikit-learn's copy."""
    try:
        df = pd.read_csv(UCI_URL, header=None)
        df.columns = FEATURES + ["species"]
        df = df.dropna()
        source = "UCI Machine Learning Repository"
    except Exception:
        iris = load_iris(as_frame=True)
        df = iris.data.copy()
        df.columns = FEATURES
        df["species"] = [f"Iris-{iris.target_names[i]}" for i in iris.target]
        source = "scikit-learn built-in copy (UCI was unreachable)"
    return df, source


@st.cache_resource
def train_model(test_size, random_state, max_iter):
    df, _ = load_data()
    x, y = df[FEATURES], df["species"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )
    model = LogisticRegression(max_iter=max_iter)
    model.fit(x_train, y_train)
    return model, x_train, x_test, y_train, y_test


df, data_source = load_data()
species_list = sorted(df["species"].unique())

# ------------------------------------------------------------------ sidebar
st.markdown(
    """
<div class="hero">
  <h1>🌸 Iris Flower Dashboard</h1>
  <p>Explore the data, predict a species and see how the model performs ✨</p>
</div>
""",
    unsafe_allow_html=True,
)

NAV = {
    "🏠 Overview": "Overview",
    "🔍 Explore Dataset": "Explore Dataset",
    "🌼 Predict Flower": "Predict Flower",
    "📊 Model Evaluation": "Model Evaluation",
}
nav_choice = st.radio("Navigate", list(NAV), horizontal=True, label_visibility="collapsed", key="nav")
page = NAV[nav_choice]

st.sidebar.title("⚙️ Model settings")
test_size = st.sidebar.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", 0, 1000, 42)
max_iter = st.sidebar.slider("Max iterations", 50, 1000, 200, 50)

model, x_train, x_test, y_train, y_test = train_model(
    test_size, int(random_state), max_iter
)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)


# ----------------------------------------------------------------- Overview
def page_overview():
    st.title("🌸 Iris Flower Classification Dashboard")
    st.write(
        "This dashboard turns our class regression analysis into an interactive app. "
        "It uses **Logistic Regression** to classify iris flowers into one of three "
        "species based on four measurements."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples", len(df))
    c2.metric("Features", len(FEATURES))
    c3.metric("Species", df["species"].nunique())
    c4.metric("Model accuracy", f"{accuracy:.1%}")

    st.subheader("About the dataset")
    st.write(
        "The famous Iris dataset (Ronald Fisher, 1936) contains 150 flowers, 50 from each "
        "of three species: *Iris setosa*, *Iris versicolor* and *Iris virginica*. "
        "For each flower, four measurements were recorded:"
    )
    st.markdown(
        "- **Sepal length** and **sepal width** (the outer green leaves)\n"
        "- **Petal length** and **petal width** (the colorful inner leaves)"
    )
    st.caption(f"Data source: {data_source}")

    left, right = st.columns(2)
    with left:
        st.subheader("Sample of the data")
        st.dataframe(df.head(10), width="stretch")
    with right:
        st.subheader("Species distribution")
        counts = df["species"].value_counts().reindex(species_list)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(
            counts.index,
            counts.values,
            color=[COLORS[s] for s in counts.index],
        )
        ax.set_ylabel("Number of samples")
        ax.set_title("Samples per species")
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("How to use this app")
    st.markdown(
        "1. **Explore Dataset** – filter the data and view different charts.\n"
        "2. **Predict Flower** – enter measurements and get a predicted species.\n"
        "3. **Model Evaluation** – see accuracy, the classification report and the confusion matrix.\n\n"
        "Use the sidebar to change how the model is trained."
    )


# ------------------------------------------------------------- Explore data
def page_explore():
    st.title("🔍 Explore Dataset")

    selected = st.multiselect("Filter by species", species_list, default=species_list)
    data = df[df["species"].isin(selected)]
    if data.empty:
        st.warning("Select at least one species to see data.")
        return

    tab_table, tab_stats, tab_scatter, tab_dist, tab_corr = st.tabs(
        ["Data table", "Statistics", "Scatter plot", "Distributions", "Correlation"]
    )

    with tab_table:
        st.write(f"Showing **{len(data)}** rows")
        st.dataframe(data, width="stretch")
        st.download_button(
            "Download filtered data (CSV)",
            data.to_csv(index=False).encode("utf-8"),
            "iris_filtered.csv",
            "text/csv",
        )

    with tab_stats:
        st.subheader("Summary statistics")
        st.dataframe(data[FEATURES].describe(), width="stretch")
        st.subheader("Mean by species")
        st.dataframe(data.groupby("species")[FEATURES].mean().round(2), width="stretch")

    with tab_scatter:
        c1, c2 = st.columns(2)
        x_feat = c1.selectbox("X axis", FEATURES, index=0, format_func=LABELS.get)
        y_feat = c2.selectbox("Y axis", FEATURES, index=1, format_func=LABELS.get)
        fig, ax = plt.subplots(figsize=(8, 5))
        for sp in selected:
            sub = data[data["species"] == sp]
            ax.scatter(sub[x_feat], sub[y_feat], label=sp, color=COLORS[sp], alpha=0.8, edgecolor="white")
        ax.set_xlabel(LABELS[x_feat])
        ax.set_ylabel(LABELS[y_feat])
        ax.set_title(f"{LABELS[x_feat]} vs {LABELS[y_feat]}")
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    with tab_dist:
        feat = st.selectbox("Feature", FEATURES, format_func=LABELS.get, key="dist_feat")
        kind = st.radio("Chart type", ["Histogram", "Box plot"], horizontal=True)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if kind == "Histogram":
            bins = st.slider("Bins", 5, 30, 15)
            for sp in selected:
                ax.hist(
                    data[data["species"] == sp][feat],
                    bins=bins,
                    alpha=0.6,
                    label=sp,
                    color=COLORS[sp],
                )
            ax.set_xlabel(LABELS[feat])
            ax.set_ylabel("Count")
            ax.legend()
        else:
            ax.boxplot(
                [data[data["species"] == sp][feat] for sp in selected],
                patch_artist=True,
                boxprops=dict(facecolor="#6E4FE0", color="#CFCBEF"),
                medianprops=dict(color="#FFC857", linewidth=2),
                whiskerprops=dict(color="#CFCBEF"),
                capprops=dict(color="#CFCBEF"),
                flierprops=dict(markeredgecolor="#CFCBEF"),
            )
            ax.set_xticks(range(1, len(selected) + 1))
            ax.set_xticklabels(selected)
            ax.set_ylabel(LABELS[feat])
        ax.set_title(f"Distribution of {LABELS[feat]}")
        st.pyplot(fig)
        plt.close(fig)

    with tab_corr:
        corr = data[FEATURES].corr()
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
        ax.set_xticks(range(len(FEATURES)))
        ax.set_yticks(range(len(FEATURES)))
        ax.set_xticklabels([LABELS[f].replace(" (cm)", "") for f in FEATURES], rotation=30, ha="right")
        ax.set_yticklabels([LABELS[f].replace(" (cm)", "") for f in FEATURES])
        for i in range(len(FEATURES)):
            for j in range(len(FEATURES)):
                ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="black" if corr.iloc[i, j] > 0.7 else "white")
        fig.colorbar(im)
        ax.set_title("Feature correlation")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------- Predict flower
def page_predict():
    st.title("🌼 Predict Flower")
    st.write("Enter the measurements of a flower and the model will predict its species.")

    # Example presets (the first one is the sample from the class code)
    presets = {
        "Custom": None,
        "Typical Setosa": (5.1, 3.5, 1.4, 0.2),
        "Typical Versicolor": (5.9, 2.8, 4.3, 1.3),
        "Typical Virginica": (6.6, 3.0, 5.5, 2.0),
    }
    choice = st.selectbox("Start from an example", list(presets))
    if choice != "Custom" and st.session_state.get("last_preset") != choice:
        for feat, val in zip(FEATURES, presets[choice]):
            st.session_state[f"in_{feat}"] = float(val)
    st.session_state["last_preset"] = choice

    cols = st.columns(4)
    values = {}
    for col, feat in zip(cols, FEATURES):
        lo, hi = float(df[feat].min()), float(df[feat].max())
        st.session_state.setdefault(f"in_{feat}", round(float(df[feat].mean()), 1))
        values[feat] = col.slider(
            LABELS[feat],
            min_value=round(lo - 0.5, 1),
            max_value=round(hi + 1.0, 1),
            step=0.1,
            key=f"in_{feat}",
        )

    sample = pd.DataFrame([values])
    pred = model.predict(sample)[0]
    proba = model.predict_proba(sample)[0]

    st.markdown("---")
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Prediction")
        st.markdown(
            f'<div class="pred-card" style="background: linear-gradient(135deg, #2A2F6B, {COLORS[pred]}88);">'
            f'<div class="emoji">{EMOJI[pred]}</div><div class="name">{pred}</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.metric("Confidence", f"{proba.max():.1%}")
        st.dataframe(
            pd.DataFrame({"Species": model.classes_, "Probability": proba.round(4)}),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.subheader("Probability by species")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.barh(model.classes_, proba, color=[COLORS[c] for c in model.classes_])
        ax.set_xlim(0, 1.18)
        ax.set_xlabel("Probability")
        for b, p in zip(bars, proba):
            ax.text(p + 0.02, b.get_y() + b.get_height() / 2, f"{p:.1%}", va="center")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Where your flower sits in the data")
    c1, c2 = st.columns(2)
    x_feat = c1.selectbox("X axis", FEATURES, index=2, format_func=LABELS.get, key="pred_x")
    y_feat = c2.selectbox("Y axis", FEATURES, index=3, format_func=LABELS.get, key="pred_y")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for sp in species_list:
        sub = df[df["species"] == sp]
        ax.scatter(sub[x_feat], sub[y_feat], label=sp, color=COLORS[sp], alpha=0.6)
    ax.scatter(
        values[x_feat], values[y_feat], color="#FFC857", edgecolor="white",
        marker="*", s=400, label="Your flower", zorder=5,
    )
    ax.set_xlabel(LABELS[x_feat])
    ax.set_ylabel(LABELS[y_feat])
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


# -------------------------------------------------------- Model evaluation
def page_evaluation():
    st.title("📊 Model Evaluation")
    st.write(
        f"Logistic Regression trained on **{len(x_train)}** samples and tested on "
        f"**{len(x_test)}** samples."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{accuracy:.2%}")
    c2.metric("Correct predictions", f"{int((y_test.values == y_pred).sum())} / {len(y_test)}")
    c3.metric("Training accuracy", f"{model.score(x_train, y_train):.2%}")
    st.markdown(
        "**📘 What these mean**\n\n"
        "- **Accuracy** – the share of test flowers the model labelled correctly "
        "(correct predictions ÷ total test flowers).\n"
        "- **Correct predictions** – the same thing as a count, e.g. 30 / 30.\n"
        "- **Training accuracy** – how well the model does on the data it learned from. "
        "If this is much higher than the test accuracy, the model may be *overfitting* "
        "(memorising instead of learning)."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(cm, cmap="magma")
        ax.set_xticks(range(len(model.classes_)))
        ax.set_yticks(range(len(model.classes_)))
        short = [c.replace("Iris-", "") for c in model.classes_]
        ax.set_xticklabels(short)
        ax.set_yticklabels(short)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        thresh = cm.max() / 2 if cm.max() else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="black" if cm[i, j] > thresh else "white", fontsize=13)
        fig.colorbar(im)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.markdown(
            "**📘 How to read it:** each **row** is the flower's *actual* species and each "
            "**column** is what the model *predicted*. The diagonal (top-left to bottom-right) "
            "shows correct predictions. Any number off the diagonal is a mistake, "
            "e.g. a 1 in the *versicolor* row and *virginica* column means a versicolor "
            "was wrongly predicted as virginica."
        )

    with right:
        st.subheader("Classification report")
        report = pd.DataFrame(
            classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        ).T
        st.dataframe(report.round(3), width="stretch")
        st.markdown(
            "**📘 What the columns mean**\n\n"
            "- **Precision** – of the flowers the model *predicted* as a species, how many really were that species. "
            "High precision = few false alarms.\n"
            "- **Recall** – of the flowers that *actually are* a species, how many the model found. "
            "High recall = few missed flowers.\n"
            "- **F1-score** – a single score that balances precision and recall "
            "(1.0 is perfect, 0 is worst).\n"
            "- **Support** – how many test flowers of that species there were.\n"
            "- **Accuracy row** – overall share of correct predictions.\n"
            "- **Macro avg** – the plain average across species (each species counts equally).\n"
            "- **Weighted avg** – the average weighted by support (bigger classes count more)."
        )

    st.subheader("Feature importance")
    coefs = pd.DataFrame(model.coef_, index=model.classes_, columns=FEATURES)
    importance = coefs.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh([LABELS[f] for f in importance.index], importance.values, color=["#FFC857", "#FF7A8A", "#2DD4BF", "#9B8CFF"][: len(importance)])
    ax.set_xlabel("Mean absolute coefficient")
    ax.set_title("Which measurements influence the model most?")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.markdown(
        "**📘 What this shows:** logistic regression learns a *coefficient* (weight) for every "
        "measurement. The bigger a coefficient is (ignoring its sign), the more that measurement "
        "pushes the model's decision, so longer bars mean more important features."
    )
    with st.expander("Show raw model coefficients"):
        st.dataframe(coefs.round(3), width="stretch")

    st.subheader("Predictions on the test set")
    results = x_test.copy()
    results["actual"] = y_test
    results["predicted"] = y_pred
    results["correct"] = results["actual"] == results["predicted"]
    st.markdown(
        "**📘 What this shows:** every flower in the test set with its real species (*actual*), "
        "the model's guess (*predicted*), and whether they match (*correct*)."
    )
    only_wrong = st.checkbox("Show only incorrect predictions")
    shown = results[~results["correct"]] if only_wrong else results
    if only_wrong and shown.empty:
        st.info("No incorrect predictions. 🎉")
    else:
        st.dataframe(shown, width="stretch")


# ------------------------------------------------------------------- router
if page == "Overview":
    page_overview()
elif page == "Explore Dataset":
    page_explore()
elif page == "Predict Flower":
    page_predict()
else:
    page_evaluation()