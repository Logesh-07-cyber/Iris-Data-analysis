import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame

df['species'] = df['target'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
df = df.drop('target', axis=1)

print(df.head())

print(df.isnull().sum())

print("rows before:", df.shape[0])
df = df.drop_duplicates()
print("rows after:", df.shape[0])

df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

print(df.describe())

print(df['species'].value_counts())

print(df.groupby('species').mean())

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='sepal_length', hue='species', kde=True)
plt.title('Sepal Length Distribution')
plt.savefig('sepal_length_distribution.png')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x='petal_length', y='petal_width', hue='species')
plt.title('Petal Length vs Petal Width')
plt.savefig('petal_scatter.png')
plt.show()

plt.figure(figsize=(10,6))
df_melt = df.melt(id_vars='species')
sns.boxplot(data=df_melt, x='variable', y='value', hue='species')
plt.title('Feature Comparison by Species')
plt.savefig('feature_boxplot.png')
plt.show()

plt.figure(figsize=(7,5))
sns.heatmap(df.drop('species', axis=1).corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png')
plt.show()
