import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# Carregar dados
data = pd.read_csv('Mall_Customers.csv')

# Visualizar as primeiras linhas
print(data.head())

# Seleção das features para clustering: 'Annual Income (k$)' e 'Spending Score (1-100)'
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Plot para ver a distribuição inicial
plt.figure(figsize=(8,5))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=data)
plt.title('Distribuição dos Clientes pelo Rendimento e Score de Gastos')
plt.show()

# Escolher número ideal de clusters usando método do cotovelo (elbow method)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title('Método do Cotovelo para Escolha do Número de Clusters')
plt.xlabel('Número de clusters')
plt.ylabel('WCSS')
plt.show()

# Escolhendo 5 clusters com base no gráfico
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
clusters = kmeans.fit_predict(X)

data['Cluster'] = clusters

# Visualizar clusters
plt.figure(figsize=(8,5))
sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', hue='Cluster', palette='Set1', data=data, s=80)
plt.title('Segmentação de Clientes com K-means')
plt.legend(title='Cluster')
plt.show()

# Exibir resumo dos clusters
print(data.groupby('Cluster').mean())
