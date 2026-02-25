import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from scipy.stats import chi2_contingency
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

st.set_page_config(layout="wide")
st.title("📊 Data Warehouse & Data Mining Dashboard")

# ================= FILE UPLOAD =================
file = st.file_uploader(
    "Upload Dataset",
    type=["csv", "xlsx", "xls", "ods"]
)

if file:

    # Read different file formats
    if file.name.endswith(".csv"):
        df = pd.read_csv(file)
    elif file.name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file)
    elif file.name.endswith(".ods"):
        df = pd.read_excel(file, engine="odf")

    st.subheader("Dataset Preview")
    st.dataframe(df)

    # ================= PREPROCESSING =================
    st.header("Preprocessing")

    if st.checkbox("Statistical Measures"):
        st.write(df.describe())

    if st.checkbox("Unique Values"):
        for col in df.columns:
            st.write(f"{col}:", df[col].unique())

    if st.checkbox("Null Values"):
        st.write(df.isnull().sum())

    if st.checkbox("Null Percentage"):
        st.write((df.isnull().sum()/len(df))*100)

    st.subheader("Data Cleaning")
    clean_method = st.selectbox(
        "Select Cleaning Method",
        ["None", "Fill Zero", "Forward Fill", "Backward Fill"]
    )

    if clean_method == "Fill Zero":
        df.fillna(0, inplace=True)
    elif clean_method == "Forward Fill":
        df.fillna(method="ffill", inplace=True)
    elif clean_method == "Backward Fill":
        df.fillna(method="bfill", inplace=True)

    if st.checkbox("Handle Noisy Data (Interpolation)"):
        df.interpolate(inplace=True)

    st.dataframe(df.head())

    # ================= BINNING =================
    st.header("Binning")

    numeric_cols = df.select_dtypes(include=np.number).columns

    if len(numeric_cols) > 0:
        col = st.selectbox("Select Column", numeric_cols)
        bins = st.slider("Number of Bins", 2, 10, 3)

        if st.button("Equal Width Binning"):
            df["Binned"] = pd.cut(df[col], bins=bins)
            st.write(df[["Binned"]].head())

        if st.button("Smoothing by Bin Mean"):
            df["Bin"] = pd.cut(df[col], bins=bins)
            df["Smoothed"] = df.groupby("Bin")[col].transform("mean")
            st.write(df[["Smoothed"]].head())

        if st.button("Smoothing by Bin Boundaries"):
            df["Bin"] = pd.cut(df[col], bins=bins)
            df["Smoothed"] = df.groupby("Bin")[col].transform(
                lambda x: np.where(abs(x-x.min()) < abs(x-x.max()), x.min(), x.max())
            )
            st.write(df[["Smoothed"]].head())

    # ================= NORMALIZATION =================
    st.header("Normalization")

    if len(numeric_cols) > 0:
        norm_col = st.selectbox("Select Column for Scaling", numeric_cols)
        method = st.selectbox("Scaling Method", ["MinMax", "Z-Score", "Robust"])

        if st.button("Apply Scaling"):
            if method == "MinMax":
                scaler = MinMaxScaler()
            elif method == "Z-Score":
                scaler = StandardScaler()
            else:
                scaler = RobustScaler()

            df[norm_col] = scaler.fit_transform(df[[norm_col]])
            st.write(df[[norm_col]].head())

    # ================= CHI SQUARE =================
    st.header("Chi-Square Test")

    cat_cols = df.select_dtypes(include="object").columns

    if len(cat_cols) >= 2:
        c1 = st.selectbox("Column 1", cat_cols)
        c2 = st.selectbox("Column 2", cat_cols)

        if st.button("Run Chi-Square"):
            table = pd.crosstab(df[c1], df[c2])
            chi2, p, dof, exp = chi2_contingency(table)
            st.write("Chi-square:", chi2)
            st.write("p-value:", p)

    # ================= DATA INTEGRATION =================
    st.header("Data Integration")

    file2 = st.file_uploader(
        "Upload Second Dataset",
        type=["csv", "xlsx", "xls", "ods"]
    )

    if file2:
        if file2.name.endswith(".csv"):
            df2 = pd.read_csv(file2)
        elif file2.name.endswith((".xlsx", ".xls")):
            df2 = pd.read_excel(file2)
        elif file2.name.endswith(".ods"):
            df2 = pd.read_excel(file2, engine="odf")

        common = list(set(df.columns).intersection(set(df2.columns)))

        if common:
            key = st.selectbox("Select Merge Key", common)
            merged = pd.merge(df, df2, on=key)
            st.write(merged.head())

    # ================= PCA =================
    st.header("PCA")

    if len(numeric_cols) > 1:
        n_comp = st.slider("Number of Components", 1, len(numeric_cols), 2)

        if st.button("Apply PCA"):
            pca = PCA(n_components=n_comp)
            reduced = pca.fit_transform(df[numeric_cols])
            st.write(pd.DataFrame(reduced).head())

    # ================= ASSOCIATION MINING =================
    st.header("Association Mining")

    if st.checkbox("Apriori"):
        transactions = df.astype(str).values.tolist()
        te = TransactionEncoder()
        te_data = te.fit(transactions).transform(transactions)
        df_te = pd.DataFrame(te_data, columns=te.columns_)
        frequent = apriori(df_te, min_support=0.2, use_colnames=True)
        rules = association_rules(frequent, metric="confidence", min_threshold=0.5)
        st.write(rules)

    if st.checkbox("FP-Growth"):
        transactions = df.astype(str).values.tolist()
        te = TransactionEncoder()
        te_data = te.fit(transactions).transform(transactions)
        df_te = pd.DataFrame(te_data, columns=te.columns_)
        frequent = fpgrowth(df_te, min_support=0.2, use_colnames=True)
        st.write(frequent)

    # ================= CLASSIFICATION =================
    st.header("Classification")

    target = st.selectbox("Select Target Column", df.columns)

    if st.button("Decision Tree"):
        X = df.select_dtypes(include=np.number).drop(columns=[target], errors="ignore")
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
        model = DecisionTreeClassifier()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        st.write("Accuracy:", accuracy_score(y_test, pred))

    if st.button("Naive Bayes"):
        X = df.select_dtypes(include=np.number).drop(columns=[target], errors="ignore")
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
        model = GaussianNB()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        st.write("Accuracy:", accuracy_score(y_test, pred))

    # ================= REGRESSION =================
    st.header("Linear Regression")

    if st.button("Run Linear Regression"):
        X = df.select_dtypes(include=np.number).drop(columns=[target], errors="ignore")
        y = df[target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
        model = LinearRegression()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        st.write("MSE:", mean_squared_error(y_test, pred))

    # ================= CLUSTERING =================
    st.header("K-Means Clustering")

    if st.button("Run KMeans"):
        X = df.select_dtypes(include=np.number)
        kmeans = KMeans(n_clusters=3, n_init=10)
        df["Cluster"] = kmeans.fit_predict(X)
        st.write(df[["Cluster"]].head())