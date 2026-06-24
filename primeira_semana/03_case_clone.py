# %%
import pandas as pd
import matplotlib.pyplot as plt
# %%
df = pd.read_parquet("data/dados_clones.parquet")
df.head()
# %%

# %%
features = [
    "Estatura(cm)",
    "Massa(em kilos)",
    "Distância Ombro a ombro",
    "Tamanho do crânio",
    "Tamanho dos pés",
]
cat_feature = ["Distância Ombro a ombro",
    "Tamanho do crânio",
    "Tamanho dos pés"
]

x = df[features]

# %%
from feature_engine import encoding

onehot = encoding.OneHotEncoder(variables=cat_feature)
onehot.fit(x)

x = onehot.transform(x)
x
# %%
from sklearn import tree

model = tree.DecisionTreeClassifier(max_depth=3)
# %%
model.fit(x,df["Status "] )

# %%
plt.figure(dpi=600)

tree.plot_tree(model,class_names=model.classes_,
               feature_names=x.columns,
               filled=True)