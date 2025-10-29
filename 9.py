import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Calculate mean of each feature grouped by species
grouped_data = df.groupby('species').mean()

# Plot grouped bar chart
grouped_data.plot(kind='bar')
plt.title("Grouped Bar Chart - Multiple Distributions of Iris Features")
plt.xlabel("Species")
plt.ylabel("Mean Value")
plt.xticks(rotation=0)
plt.legend(title="Features")
plt.show()
