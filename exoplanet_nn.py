import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Extracting from dataset
df1=pd.read_csv("datasets/exodata.csv")
# print(df.shape)  # (9564,8)
df=df1.iloc[0:6000]

features=["koi_period", "koi_depth", "koi_duration", "koi_model_snr", "koi_steff", "koi_srad"]
df=df.dropna(subset=features)

X=df[features].values
output=df["koi_disposition"].values

# hot encoding
y=np.zeros(len((output),3))
for i in range(len(output)):
    if output[i]=="FALSE POSITIVE":
        y[i][0]=1
    elif output[i]=="CANDIDATE":
        y[i][1]=1
    else:
        y[i][2]=1





