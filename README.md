June Month Task - Iris Dataset Analysis

I used the Iris dataset for this task.

Steps done:
1. Loaded the dataset using pandas (from sklearn).
2. Checked for missing values - there were none.
3. Found and removed 1 duplicate row (150 rows -> 149 rows).
4. Renamed columns to simpler names.
5. Got summary statistics using describe().
6. Made 4 graphs.

Files:
- iris_analysis_v2.py - the code
- sepal_length_distribution.png
- petal_scatter.png
- feature_boxplot.png
- correlation_heatmap.png

Insights:

1. Petal length and petal width are the best features for separating species. Setosa has very small petals (avg length 1.46cm) compared to virginica (avg length 5.56cm).

2. Setosa is very different from the other two species. In the scatter plot it forms its own separate group.

3. Versicolor and virginica overlap a bit in petal width (1.33cm vs 2.03cm avg), so they are harder to tell apart than setosa.

4. Petal length and petal width are highly correlated with each other (around 0.96), so when one increases the other usually increases too.

5. Sepal width has the weakest correlation with the other features, so it is not very useful for telling species apart.
