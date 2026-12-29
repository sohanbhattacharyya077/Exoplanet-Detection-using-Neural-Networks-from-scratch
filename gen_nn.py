import numpy as np

class NeuralN_1L:
    def __init__(self, hl_size):
        # initialising size of hidden layer 
        self.hidden_size=hl_size
        
    def init_parameters(self,X,Y):  
        self.W1=np.random.randn(self.hidden_size, X.shape[0])
        self.b1=np.zeros((self.hidden_size, 1))
        self.W2=np.random.randn(Y.shape[0], self.hidden_size)
        self.b2=np.zeros((Y.shape[0], 1))

    def relu(self, Z):
        return np.max(0, Z)

    def softmax(self, ZL):  # ZL consists of each column corr to mth training data output
        expZ=np.exp(ZL)
        Dr=np.sum(expZ, axis=0)  # normalizing factor for each column ie each data
        for j in range(len(ZL[0])):
            expZ[:,j]/=Dr[j]
        return expZ

    def forward_prop(self, X):
        # Propagation equations:
        self.Z1 = self.W1 @ X + self.b1
        self.A1 = self.relu(self.Z1) # ..layer1

        self.Z2 = self.W2 @ self.A1 + self.b2
        self.AL = self.softmax(self.Z2)  #.. output layer
        return self.AL          # y_pred=AL

    def cross_entropy(self, Y):
        cost=-np.sum(Y*np.log(self.AL))
        return cost/Y.shape[1]
    