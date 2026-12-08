import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

def train(path):
    df = pd.read_csv(path)
    y = df.pop("SalePrice")
    X = df.drop(columns=["Id"], errors="ignore")
    X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
    numeric = X.select_dtypes(include="number").columns
    categorical = X.columns.difference(numeric)
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical)])
    model = make_pipeline(prep, RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    a,b,c,d = train_test_split(X,y,test_size=.2,random_state=42)
    model.fit(a,c)
    p = model.predict(b)
    print({"MAE":mean_absolute_error(d,p),"R2":r2_score(d,p)})
    plt.scatter(p,d-p,alpha=.5)
    plt.axhline(0)
    plt.xlabel("Predicted price")
    plt.ylabel("Residual")
    plt.savefig("residuals.png")
    joblib.dump(model,"model.joblib")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    train(parser.parse_args().csv)
