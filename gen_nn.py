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
        return np.maximum(0, Z)

    def softmax(self, ZL):  # ZL consists of each column corr to mth training data output
        ZL = ZL - np.max(ZL, axis=0, keepdims=True)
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

    # Computing gradients by back propagation
    def back_prop(self, X, Y):
        m=Y.shape[1]

        # Layer 1
        dZ2=self.AL-Y    # dJ/dZ2
        dW2=(dZ2 @ (self.A1).T)/m   # dJ/dW2=dJ/dZ2*dZ2/dW2
        db2=np.sum(dZ2, axis=1, keepdims=True)/m  # dJ/dZ2 * dZ2/db2
        
        # Layer 2
        dA1=(self.W2).T @ dZ2
        dZ1=dA1*(self.Z1>0) # deriavtive of relu: indicator z>0
        dW1=(dZ1 @ X.T)/m
        db1=np.sum(dZ1, axis=1, keepdims=True)/m

        return dW1, db1, dW2, db2

    # Training
    def batch_grad_desc(self, X, Y, alpha, itn): 
        self.init_parameters(X,Y)
        self.Loss_tracker=[]
        for i in range(itn):
            self.forward_prop(X)    # updating all values
            dW1, db1, dW2, db2=self.back_prop(X, Y)  # gradients
            # Updating
            self.W1-=alpha*dW1
            self.b1-=alpha*db1
            self.W2-=alpha*dW2
            self.b2-=alpha*db2
            (self.Loss_tracker).append(self.cross_entropy(Y))  

    
    # Creating a mini batch gd func to reduce computation time
    def mini_batch_gd(self, X, Y, alpha, batch_size, itn):
        self.init_parameters(X,Y)
        self.Cost_upd=[]
        self.Cost_itn=[]
        m=X.shape[1]
        nbatch=m//batch_size+1   # no of batches
        
        for i in range(itn):   # repeating on the entire set of batches
            for j in range(nbatch):
                # extracting batches
                start=j*batch_size
                end=min((j+1)*batch_size, m)  # for the last incomplete batch
                X_batch=X[:, start:end]
                Y_batch=Y[:, start:end]

                # applying grad desc
                self.forward_prop(X_batch)
                dW1, db1, dW2, db2=self.back_prop(X_batch, Y_batch)
                # Updating
                self.W1-=alpha*dW1
                self.b1-=alpha*db1
                self.W2-=alpha*dW2
                self.b2-=alpha*db2

                # Computing loss after each updation
                self.Cost_upd.append(self.cross_entropy(Y_batch))

            # Compputing loss wrt Y after each itn
            self.forward_prop(X)
            self.Cost_itn.append(self.cross_entropy(Y))
            

            






    def predict(self, X):   # works for both single training data(n,1), or set (n,m)
        y_pred=self.forward_prop(X)
        # this consists of probabilities of all classes
        return np.argmax(y_pred, axis=0)  # returning class index

    def accuracy(self, X, Y):  # passing test batch here
        pred=self.predict(X)
        actual=np.argmax(Y, axis=0)
        acc=np.sum(pred==actual)/Y.shape[1]
        return acc*100

    



    