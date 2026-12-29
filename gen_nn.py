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

    def relu(self, z):
        return np.max(0, z)

    def softmax(self, Z):
        exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)