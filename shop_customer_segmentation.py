# Shop Customer Grouping (Customer Segmentation) - K-Means pipeline
# Paste each "CELL" block into its own Colab cell, in order.

# ============ CELL 1: Setup (Developers) ============
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

# ============ CELL 2: Dataset Collection ============
# Option A (recommended): upload "Mall_Customers.csv" (Kaggle: Mall Customer Segmentation Data)
# Columns: CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
try:
    df = pd.read_csv("Mall_Customers.csv")
    print("Loaded Mall_Customers.csv")
except FileNotFoundError:
    # Option B: synthetic fallback so the notebook always runs
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "CustomerID": range(1, n + 1),
        "Gender": rng.choice(["Male", "Female"], n),
        "Age": rng.integers(18, 70, n),
        "Annual Income (k$)": np.clip(rng.normal(60, 25, n), 15, 140).astype(int),
        "Spending Score (1-100)": rng.integers(1, 100, n),
    })
    print("Using synthetic data")

print(df.shape)
display(df.head())
display(df.describe())

# ============ CELL 3: Data Preprocessing ============
print("Missing values:\n", df.isnull().sum())
print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates().dropna()

df["Gender_Code"] = df["Gender"].map({"Male": 0, "Female": 1})

features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
X = df[features]
X_scaled = StandardScaler().fit_transform(X)   # K-Means is distance-based, so scale

# Quick EDA
sns.pairplot(df[features + ["Gender"]], hue="Gender")
plt.show()

# ============ CELL 4: Algorithm Selection (K-Means + justification) ============
# K-Means: simple, fast, interpretable centroids -> good for business segments.
# Compared against Hierarchical and DBSCAN in Cell 6.
inertia, sil = [], []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X_scaled, km.labels_))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(K_range, inertia, "o-"); ax[0].set_title("Elbow Method"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(K_range, sil, "o-"); ax[1].set_title("Silhouette Score"); ax[1].set_xlabel("k")
plt.show()

best_k = list(K_range)[int(np.argmax(sil))]
print("Best k by silhouette:", best_k)

# ============ CELL 5: Train final model ============
K = best_k  # or set manually (e.g. 5 for the classic Mall dataset)
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# ============ CELL 6: Model Testing and Evaluation ============
labels = df["Cluster"]
print("Silhouette Score      :", round(silhouette_score(X_scaled, labels), 3), "(higher is better, max 1)")
print("Davies-Bouldin Index  :", round(davies_bouldin_score(X_scaled, labels), 3), "(lower is better)")
print("Calinski-Harabasz     :", round(calinski_harabasz_score(X_scaled, labels), 1), "(higher is better)")

# Compare with other algorithms
agg = AgglomerativeClustering(n_clusters=K).fit_predict(X_scaled)
print("\nHierarchical silhouette:", round(silhouette_score(X_scaled, agg), 3))
db = DBSCAN(eps=0.6, min_samples=5).fit_predict(X_scaled)
if len(set(db)) > 1:
    mask = db != -1
    if len(set(db[mask])) > 1:
        print("DBSCAN silhouette      :", round(silhouette_score(X_scaled[mask], db[mask]), 3))

# Visualise clusters (2D PCA + income vs spending)
pca = PCA(n_components=2).fit_transform(X_scaled)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(x=pca[:, 0], y=pca[:, 1], hue=labels, palette="tab10", ax=ax[0]); ax[0].set_title("Clusters (PCA view)")
sns.scatterplot(data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Cluster", palette="tab10", ax=ax[1])
ax[1].set_title("Income vs Spending Score")
plt.show()

# ============ CELL 7: Interpret segments (for Documentation/Report) ============
profile = df.groupby("Cluster")[features].mean().round(1)
profile["Size"] = df["Cluster"].value_counts().sort_index()
display(profile)

def name_segment(row):
    inc, sp = row["Annual Income (k$)"], row["Spending Score (1-100)"]
    med_i, med_s = df["Annual Income (k$)"].median(), df["Spending Score (1-100)"].median()
    if inc >= med_i and sp >= med_s: return "High income / High spend (VIP - reward & retain)"
    if inc >= med_i and sp < med_s:  return "High income / Low spend (target with promotions)"
    if inc < med_i and sp >= med_s:  return "Low income / High spend (loyalty offers)"
    return "Low income / Low spend (low priority, budget deals)"

profile["Segment"] = profile.apply(name_segment, axis=1)
display(profile)

# ============ CELL 8: Predict a new customer (Demo for Presenter) ============
scaler = StandardScaler().fit(X)
kmeans_demo = KMeans(n_clusters=K, n_init=10, random_state=42).fit(scaler.transform(X))
new_customer = pd.DataFrame([[30, 80, 85]], columns=features)  # Age, Income, Spending
print("New customer belongs to cluster:", kmeans_demo.predict(scaler.transform(new_customer))[0])

df.to_csv("customers_with_clusters.csv", index=False)
