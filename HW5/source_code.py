import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.utils import resample
import matplotlib.pyplot as plt

df = pd.read_csv("mushroom.csv")

df_clean = df.drop(columns=["poisonous"]).replace("?", "unknown")

encoder = OneHotEncoder(sparse_output=False)
X_encoded = encoder.fit_transform(df_clean)

X_sample = resample(X_encoded, n_samples=1000, random_state=42)

sil_scores = []
k_range = range(2, 15)
for k in k_range:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_sample)
    sil_scores.append(silhouette_score(X_sample, labels))

plt.figure(figsize=(8, 5))
plt.plot(k_range, sil_scores, marker='o')
plt.title("Silhouette Score vs Number of Clusters (Sample of 1000)")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.grid(True)
plt.show()
