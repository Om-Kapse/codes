import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load iris dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

# Count of species (single distribution bar chart)
species_count = df['species'].value_counts()

# Plot bar chart
species_count.plot(kind='bar')
plt.title("Bar Chart - Single Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.show()
