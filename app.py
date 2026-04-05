import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart Data Analyzer", layout="wide")

st.title("🤖 Assignment 3: Smart Data Analyzer")

st.write("Upload a dataset and analyze statistics, probability, similarity, and visual comparisons.")

# Upload CSV
uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head())

    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    if numeric_columns:
        # -------------------------
        # 1. Statistical Summary
        # -------------------------
        st.subheader("📊 Statistical Summary")
        st.dataframe(df[numeric_columns].describe())

        # -------------------------
        # 2. Probability Insights
        # -------------------------
        st.subheader("🎯 Probability Insights for Selected Range")

        prob_column = st.selectbox("Select Numeric Column for Probability", numeric_columns)

        min_val = float(df[prob_column].min())
        max_val = float(df[prob_column].max())

        range_min, range_max = st.slider(
            "Select Range",
            min_value=min_val,
            max_value=max_val,
            value=(min_val, max_val)
        )

        filtered = df[(df[prob_column] >= range_min) & (df[prob_column] <= range_max)]
        probability = len(filtered) / len(df) if len(df) > 0 else 0

        st.write(f"Probability that **{prob_column}** lies between **{range_min:.2f}** and **{range_max:.2f}**:")
        st.success(f"**{probability:.4f}** ({probability*100:.2f}%)")

        # -------------------------
        # 3. Dot Product Similarity
        # -------------------------
        st.subheader("🔗 Similarity Between Two Rows (Dot Product)")

        row1 = st.number_input("Select First Row Index", min_value=0, max_value=len(df)-1, value=0, step=1)
        row2 = st.number_input("Select Second Row Index", min_value=0, max_value=len(df)-1, value=min(1, len(df)-1), step=1)

        vector1 = df.loc[row1, numeric_columns].fillna(0).values
        vector2 = df.loc[row2, numeric_columns].fillna(0).values

        dot_product = np.dot(vector1, vector2)

        # Cosine similarity
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)

        if norm1 != 0 and norm2 != 0:
            cosine_similarity = dot_product / (norm1 * norm2)
        else:
            cosine_similarity = 0

        st.write(f"**Dot Product:** {dot_product:.4f}")
        st.write(f"**Cosine Similarity:** {cosine_similarity:.4f}")

        # -------------------------
        # 4. Visual Comparison Chart
        # -------------------------
        st.subheader("📈 Visual Comparison of Two Rows")

        compare_df = pd.DataFrame({
            "Feature": numeric_columns,
            f"Row {row1}": vector1,
            f"Row {row2}": vector2
        })

        st.dataframe(compare_df)

        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(numeric_columns))
        width = 0.35

        ax.bar(x - width/2, vector1, width, label=f"Row {row1}")
        ax.bar(x + width/2, vector2, width, label=f"Row {row2}")

        ax.set_xticks(x)
        ax.set_xticklabels(numeric_columns, rotation=45)
        ax.set_ylabel("Values")
        ax.set_title("Row Comparison")
        ax.legend()

        st.pyplot(fig)

        # -------------------------
        # 5. Insight Generation
        # -------------------------
        st.subheader("🧠 Generated Insights")

        # Statistical insight
        selected_stat_col = st.selectbox("Select Column for Detailed Insight", numeric_columns)
        col_data = df[selected_stat_col].dropna()

        mean_val = col_data.mean()
        median_val = col_data.median()
        std_val = col_data.std()

        if mean_val > median_val:
            skew = "right-skewed"
        elif mean_val < median_val:
            skew = "left-skewed"
        else:
            skew = "symmetric"

        st.write(f"""
        ### Insights for **{selected_stat_col}**
        - Mean: **{mean_val:.2f}**
        - Median: **{median_val:.2f}**
        - Standard Deviation: **{std_val:.2f}**
        - Distribution appears **{skew}**.
        - Probability in selected range: **{probability*100:.2f}%**
        - Dot product between row **{row1}** and row **{row2}** is **{dot_product:.2f}**.
        - Cosine similarity is **{cosine_similarity:.4f}**, which helps measure how similar the two rows are in direction.
        """)

        # Histogram
        st.subheader("📉 Histogram of Selected Column")
        fig2, ax2 = plt.subplots()
        ax2.hist(col_data, bins=20, edgecolor="black")
        ax2.set_title(f"Histogram of {selected_stat_col}")
        ax2.set_xlabel(selected_stat_col)
        ax2.set_ylabel("Frequency")
        st.pyplot(fig2)

    else:
        st.warning("No numeric columns found in the uploaded dataset.")
else:
    st.info("Please upload a CSV file to start analyzing.")
