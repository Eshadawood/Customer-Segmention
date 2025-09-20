#!/usr/bin/env python
# coding: utf-8

# In[11]:


# Mall Customers Clustering

# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN


# In[12]:


# 1. Load dataset
data = pd.read_csv(r"C:\Users\eshad\Downloads\Mall_Customers.csv")
print(data.head())


# In[13]:


# We'll use Annual Income and Spending Score for clustering
X = data[["Annual Income (k$)", "Spending Score (1-100)"]]


# In[14]:


# 2. Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[15]:


# 3. KMeans Clustering
kmeans = KMeans(n_clusters=5, random_state=42, n_init="auto")
data["KMeans_Cluster"] = kmeans.fit_predict(X_scaled)


# In[16]:


# Average Spending Score per KMeans cluster
kmeans_avg = data.groupby("KMeans_Cluster")["Spending Score (1-100)"].mean()
print("\n📊 Average Spending per KMeans Cluster:")
print(kmeans_avg)


# In[17]:


# Visualization: KMeans
plt.figure(figsize=(6,5))
sns.scatterplot(x=data["Annual Income (k$)"], 
                y=data["Spending Score (1-100)"], 
                hue=data["KMeans_Cluster"], palette="Set2", s=60)
plt.title("KMeans Clustering of Customers")
plt.show()


# In[18]:


# 4. DBSCAN Clustering
# eps = neighborhood size, min_samples = minimum points per cluster
dbscan = DBSCAN(eps=0.5, min_samples=5)
data["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)

# Average Spending Score per DBSCAN cluster (ignore noise = -1)
dbscan_avg = data[data["DBSCAN_Cluster"] != -1].groupby("DBSCAN_Cluster")["Spending Score (1-100)"].mean()
print("\n📊 Average Spending per DBSCAN Cluster:")
print(dbscan_avg)

# Visualization: DBSCAN
plt.figure(figsize=(6,5))
sns.scatterplot(x=data["Annual Income (k$)"], 
                y=data["Spending Score (1-100)"], 
                hue=data["DBSCAN_Cluster"], palette="tab10", s=60)
plt.title("DBSCAN Clustering of Customers")
plt.show()


# In[ ]:




