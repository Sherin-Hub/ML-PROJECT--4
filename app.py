import os
os.environ["OMP_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Title
st.title("😂 Meme Personality Detector")
st.write("Machine Learning Project using K-Means Clustering")

st.write("Rate your meme preferences from 1 to 10")

# User input sliders
dark = st.slider("Dark Humor Score", 1, 10, 5)
wholesome = st.slider("Wholesome Meme Score", 1, 10, 5)
sarcasm = st.slider("Sarcasm Level", 1, 10, 5)
relatable = st.slider("Relatable Meme Score", 1, 10, 5)

# Sample dataset
data = {
    "DarkHumor":[9,8,7,2,3,1,5,6,2,8],
    "Wholesome":[2,3,1,9,8,9,5,4,7,2],
    "Sarcasm":[8,7,6,3,2,1,5,6,3,7],
    "Relatable":[6,7,5,8,9,7,6,5,8,6]
}

df = pd.DataFrame(data)

# Train model
model = KMeans(n_clusters=3, random_state=42)
model.fit(df)

# Button to predict personality
if st.button("Find My Meme Personality"):

    user_input = np.array([[dark, wholesome, sarcasm, relatable]])
    cluster = model.predict(user_input)[0]

    if cluster == 0:
        st.success("😈 You are a DARK MEME LORD")
    elif cluster == 1:
        st.success("😊 You are a WHOLESOME MEME ANGEL")
    else:
        st.success("😏 You are a SARCASM MASTER")

    # Create cluster graph
    clusters = model.predict(df)

    fig, ax = plt.subplots()

    ax.scatter(df["DarkHumor"], df["Sarcasm"], c=clusters, cmap="rainbow", s=100)

    centers = model.cluster_centers_
    ax.scatter(centers[:,0], centers[:,2], c="black", s=200, marker="X")

    ax.set_xlabel("Dark Humor")
    ax.set_ylabel("Sarcasm")
    ax.set_title("Meme Personality Clusters")

    st.pyplot(fig)