# %%
import pandas as pd

url = "https://docs.google.com/spreadsheets/d/1YQBQ3bu1TCmgrRch1gzW5O4Jgc8huzUSr7VUkxg0KIw/export?gid=283387421&format=csv"

df = pd.read_csv(url)
df.head()
# %%
df = df.replace({"Sim":1,"Não":0})

nums_vars = [
    "Curte games?",
    "Curte futebol?",
    "Curte livros?",
    "Curte jogos de tabuleiro?",
    "Curte jogos de fórmula 1?",
    "Curte jogos de MMA?",
    "Idade"
]

dummy_vars =[
    "Como conheceu o Téo Me Why?",
    "Quantos cursos acompanhou do Téo Me Why?",
    "Estado que mora atualmente",
    "Área de Formação",
    "Tempo que atua na área de dados", 
    "Posição da cadeira (senioridade)",
    ]

df_analise = pd.get_dummies(df[dummy_vars]).astype(int)
df_analise[nums_vars] = df[nums_vars].copy()
df_analise["Pessoa feliz"] = df["Você se considera uma pessoa feliz?"].copy()


# %%
# Variáveis
features = df_analise.columns[:-1].tolist()
X = df_analise[features]
y = df_analise['Pessoa feliz'].astype(int)

# Modelos
from sklearn import tree
from sklearn import naive_bayes
from sklearn import linear_model

# Modelo Arvore
arvore = tree.DecisionTreeClassifier(random_state=42,
                                     min_samples_leaf=5)
arvore.fit(X,y)

# Naive Bayes
naive = naive_bayes.GaussianNB()
naive.fit(X,y)

# Logistic
reg = linear_model.LogisticRegression(penalty=None,fit_intercept=True)
reg.fit(X,y)
# %%
# Arvore
arvore_predict = arvore.predict(X)
arvore_predict
df_predict = df_analise[["Pessoa feliz"]].astype(int)
df_predict["predict arvore"] = arvore_predict
df_predict["proba arvore"] = arvore.predict_proba(X)[:,1]

# Naive
df_predict["predict naive"] = naive.predict(X)
df_predict["proba naive"] = naive.predict_proba(X)[:,1]

# Logistic
df_predict["predict reg"] = reg.predict(X)
df_predict["proba reg"] = reg.predict_proba(X)[:,1]


# %%
from sklearn import metrics

# Arvore
acc_arvore = metrics.accuracy_score(df_predict["Pessoa feliz"],df_predict["predict arvore"])
precisao_arvore = metrics.precision_score(df_predict["Pessoa feliz"],df_predict["predict arvore"])
recall_arvore = metrics.recall_score(df_predict["Pessoa feliz"],df_predict["predict arvore"])
roc_arvore = metrics.roc_curve(df_predict["Pessoa feliz"],df_predict["proba arvore"])
auc_arvore = metrics.roc_auc_score(df_predict["Pessoa feliz"],df_predict["proba arvore"])

# Naive
acc_naive = metrics.accuracy_score(df_predict["Pessoa feliz"],df_predict["predict naive"])
precisao_naive = metrics.precision_score(df_predict["Pessoa feliz"],df_predict["predict naive"])
recall_naive = metrics.recall_score(df_predict["Pessoa feliz"],df_predict["predict naive"])
roc_naive = metrics.roc_curve(df_predict["Pessoa feliz"],df_predict["proba naive"])
auc_naive = metrics.roc_auc_score(df_predict["Pessoa feliz"],df_predict["proba naive"])


# Logistic
acc_reg = metrics.accuracy_score(df_predict["Pessoa feliz"],df_predict["predict reg"])
precisao_reg = metrics.precision_score(df_predict["Pessoa feliz"],df_predict["predict reg"])
recall_reg = metrics.recall_score(df_predict["Pessoa feliz"],df_predict["predict reg"])
roc_reg = metrics.roc_curve(df_predict["Pessoa feliz"],df_predict["proba reg"])
auc_reg = metrics.roc_auc_score(df_predict["Pessoa feliz"],df_predict["proba reg"])


# %%
import matplotlib.pyplot as plt

plt.title("ROC Curve")
plt.plot(roc_arvore[0],roc_arvore[1],"o-")
plt.plot(roc_naive[0],roc_naive[1],"o-")
plt.plot(roc_reg[0],roc_reg[1],"o-")
plt.grid(True)

plt.xlabel("1 - Especificidade")
plt.ylabel("Recall")

plt.legend([f"Arvore: {auc_arvore:.2f}",
            f"Naive: {auc_naive:2f}",
            f"Reg. Log.: {auc_reg:.2f}"])

plt.tight_layout()
plt.show()

# %%
pd.Series({"model":reg,"featires":features}).to_pickle("model_feliz.pkl")
# %%
