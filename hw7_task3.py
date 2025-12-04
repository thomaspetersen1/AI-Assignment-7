import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

data = np.loadtxt('diabetes.csv', delimiter=',', skiprows=1)
[n,p] = np.shape(data)

# training data 
num_train = int(0.5*n)
sample_train = data[0:num_train,0:-1]
label_train = data[0:num_train,-1]
# testing data 
num_test = int(0.5*n)
sample_test = data[n-num_test:,0:-1]
label_test = data[n-num_test:,-1]

# ----------------------- #
# --- Hyper-Parameter --- #
# ----------------------- #
# k_values = [2, 5, 20, 50, 150]
# m_values = [1, 2, 3, 5, 8]
k = 30
m = 5

activation_functions = ['identity', 'logistic', 'tanh', 'relu']

er_train_a = []
er_test_a = []
for function in activation_functions: 
    
    # train a MLP classification model 
    mlp = MLPClassifier(hidden_layer_sizes=(k,) * m,
                        activation=function, 
                        max_iter=2000, random_state=42)
    
    mlp.fit(sample_train, label_train)
    
    # evaluate training error and testing error 
    pred_train = mlp.predict(sample_train)
    pred_test = mlp.predict(sample_test)

    er_train = 1 - accuracy_score(label_train, pred_train)
    er_test = 1 - accuracy_score(label_test, pred_test)

    er_train_a.append(er_train)
    er_test_a.append(er_test)
   
for function, er_train, er_test in zip(activation_functions, er_train_a, er_test_a):
    print(f"{function}: Training Error: {er_train}, Testing Error: {er_test}")