import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell("# 🏡 House Price Prediction"))

cells.append(nbf.v4.new_code_cell("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
"""))

cells.append(nbf.v4.new_code_cell("""
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'area': np.random.randint(500, 4000, n),
    'bedrooms': np.random.randint(1, 6, n),
    'bathrooms': np.random.randint(1, 5, n),
    'age': np.random.randint(0, 30, n),
    'parking': np.random.randint(0, 3, n),
    'location': np.random.choice(['Urban','Suburban','Rural'], n),
    'furnished': np.random.choice(['Yes','No'], n)
})

data['price'] = data['area'] * 120 + data['bedrooms'] * 500000
data.head()
"""))

cells.append(nbf.v4.new_code_cell("""
le1 = LabelEncoder()
le2 = LabelEncoder()

data['location'] = le1.fit_transform(data['location'])
data['furnished'] = le2.fit_transform(data['furnished'])

data.head()
"""))

cells.append(nbf.v4.new_code_cell("""
X = data.drop('price', axis=1)
y = data['price']

model = RandomForestRegressor()
model.fit(X, y)

print("Model trained successfully")
"""))

nb["cells"] = cells

with open("notebooks/analysis.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook created successfully!")