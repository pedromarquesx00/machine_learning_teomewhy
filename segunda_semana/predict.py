# %%
import mlflow.sklearn
import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:5000/")

models = mlflow.search_registered_models(filter_string="name = 'model_churn'")

latest_version = max([i.version for i in models[0].latest_versions])

model = mlflow.sklearn.load_model(f"models:/model_churn/{latest_version}")
feature = model.feature_names_in_

# %%
df = pd.read_csv("../data/abt_churn.csv")
amostra = df[df["dtRef"] == df["dtRef"].max()].sample(3)
amostra = amostra.drop("flagChurn",axis=1)

# %%
predicao = model.predict_proba(amostra[feature])[:,1]
amostra["proba"] = predicao
amostra