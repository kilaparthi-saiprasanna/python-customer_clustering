
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
data = {
    'Age': [20, 22, 25, 28, 30, 35, 40, 45, 50, 55],
    'Annual_Income': [20, 22, 25, 28, 30, 60, 65, 70, 75, 80]
}
df = pd.DataFrame(data)

print("Customer Data:")
print(df)
X = df[['Age', 'Annual_Income']]
wcss = []

for i in range(1, 8):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)
plt.plot(range(1, 8), wcss, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Step 5: Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X)
print("\nCustomer Groups:")
print(df)

plt.scatter(
    df['Age'],
    df['Annual_Income'],
    c=df['Cluster'],
    cmap='rainbow',
    s=100
)

plt.title("Customer Segmentation Using K-Means")
plt.xlabel("Age")
plt.ylabel("Annual Income")
plt.show()
