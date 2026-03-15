import pandas as pd
from sklearn.cluster import KMeans

# Dataset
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

# Function to predict personality
def predict_personality(dark, wholesome, sarcasm, relatable):

    user = [[dark, wholesome, sarcasm, relatable]]
    cluster = model.predict(user)[0]

    if cluster == 0:
        return "😈 You are a DARK MEME LORD"
    elif cluster == 1:
        return "😊 You are a WHOLESOME MEME ANGEL"
    else:
        return "😏 You are a SARCASM MASTER"