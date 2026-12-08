import pandas as pd
from train import train
def test_training(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    n=40
    pd.DataFrame({"SalePrice":[100000+i*2000 for i in range(n)],"TotalBsmtSF":[500+i for i in range(n)],"1stFlrSF":[800+i*10 for i in range(n)],"2ndFlrSF":[0]*n,"Neighborhood":["A","B"]*(n//2)}).to_csv("sample.csv",index=False)
    train("sample.csv")
    assert (tmp_path/"model.joblib").exists()
    assert (tmp_path/"residuals.png").exists()
