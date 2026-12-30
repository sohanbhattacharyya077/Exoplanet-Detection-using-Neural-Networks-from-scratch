import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Extracting from dataset
df=pd.read_csv("datasets/exodata.csv")
# print(df.shape)  # (9564,8)

features=["koi_period", "koi_depth", "koi_duration", "koi_model_snr", "koi_steff", "koi_srad"]
df=df.dropna(subset=features)

X=df[features].values
output=df["koi_disposition"].values

# hot encoding
y=np.zeros((len(output),3))
for i in range(len(output)):
    if output[i]=="FALSE POSITIVE":
        y[i][0]=1
    elif output[i]=="CANDIDATE":
        y[i][1]=1
    else:
        y[i][2]=1

# Shuffling data
np.random.seed(42)
indices = np.random.permutation(X.shape[0])
X = X[indices]
y = y[indices]

# Splitting datasets
p=7000
X_train=X[0:p,:].T
Y_train=y[0:p,:].T

X_test=X[p:,:].T
Y_test=y[p:,:].T

# Standardizing features to avoid vanishing or exploding grads
mu = np.mean(X_train.T, axis=0)
sigma = np.std(X_train.T, axis=0)
sigma[sigma == 0] = 1

X_train = ((X_train.T-mu)/sigma).T
X_test = ((X_test.T-mu)/sigma).T


##########################
# TRAINING
from gen_nn import NeuralN_1L
import time

print("\nMini Batch Grad Desc") 

t1=time.time()
nn=NeuralN_1L(hl_size=8)   # neural network object
nn.mini_batch_gd(X_train, Y_train, alpha=0.1, batch_size=501, itn=5000)

t2=time.time()

print("Training accuracy:", nn.accuracy(X_train, Y_train))
print("Testing accuracy:", nn.accuracy(X_test, Y_test))

print("Time taken=", t2-t1)



##############

pred = nn.predict(X_test)

for i, name in enumerate(["FALSE POSITIVE", "CANDIDATE", "CONFIRMED"]):
    print(name, np.sum(pred == i))

pred = nn.predict(X_test)
actual = np.argmax(Y_test, axis=0)

cm = np.zeros((3, 3), dtype=int)

for a, p in zip(actual, pred):
    cm[a, p] += 1

print(cm)


# Plotting cost functions

plt.plot(nn.Cost_itn[2:])
plt.xlabel("Iterations")
plt.ylabel("Cross Entropy Loss")
plt.grid()
plt.title("MiniBGD Cost vs Iterations")

plt.savefig("results/Cost_vs_Itn_for_MiniBGD.jpg")
plt.show()


# Plotting decision boundaries taking two features
Xg=X[:,:2]
meanX=np.mean(X, axis=1, keepdims=True) # other four features are held at their standardised means
x_min,x_max = X[0].min(), X[0].max()
y_min,y_max = X[1].min(), X[1].max()
xx,yy=np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

