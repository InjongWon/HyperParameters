# 1. loading dataset
# 2. Non regularized model
# 3. L2 Regularization
# 4. Dropout
from re import L
import numpy as np
import matplotlib.pyplot as plt 
import sklearn
import sklearn.datasets
import scipy.io
from reg_utils import sigmoid, relu, plot_decision_boundary, initialize_parameters, load_2D_dataset, predict_dec
from reg_utils import compute_cost, predict, forward_propagation, backward_propagation, update_parameters
from testCases import *
from public_tests import *


train_X, train_Y, test_X, test_y = load_2d_dataset()

def model(X,Y, learning_rate, num_iters, print_cost, lambd, keep_prob):
    """
    Three layers NN: Linear -> ReLU -> Linear- > ReLU-> Linear -> Sigmoid
    retrun: parameters learned by model 

    """
    grads = {}
    costs = []
    m = X.shape[1]
    layers_dims = [X.shape[0], 20,3,1]
    
    parameters = initialize_parameters(layers_dims)
    
    for i in range(0, num_iters):
        if keep_prob == 1:
            a3, cache = forward_propagation(X, parameters)
        elif keep_prob < 1:
            a3, cache = forward_propagation_with_dropout(X,parameters, keep_prob)
            
        #cost J function
        if lambd == 0:
            cost = compute_cost(a3, Y)
        else:
            cost = compute_cost_with_regularization(a3,Y,parameters, lambd)
        
        assert(lambd == 0 or keep_prob ==1) 
        
        if lambd ==0 and keep_prob ==1:
            grads = back_propagation(X,Y,cache)
        
        elif lambd !=0:
            grads = backward_propagation_with_regularization(X,Y, cache, lambd)
        elif keep_prob < 1:
            grads = backward_propagation_with_dropout(X,Y,cache, keep_prob)
        
        parameters = update_parameters(parameters, grads, learning_rate) # update weights 
        
    plt.plot(costs)
    plt.ylabel('cost')
    plt.xlabel('iterations (x1,000)')
    plt.title("Learning rate =" + str(learning_rate))
    plt.show()
    
    return parameters

parameters = model(train_X, train_Y)
print ("On the training set:")
predictions_train = predict(train_X, train_Y, parameters)
print ("On the test set:")
predictions_test = predict(test_X, test_Y, parameters)


# without regularization it gives training 94% and testing 91% which is close enough but in other cases might be big 

def compute_cost_with_regularization(A3, Y, parameters, lambd):
    m = Y.shape[1] 
    W1 = parameters["W1"]
    W2 = parameters["W2"]
    W3 = parameters["W3"]
    
    cross_entropy_cost = compute_cost(A3,Y) # cross entroy 
    
    # now we need to add in penalty for large weights 
    
    L2_regularization_cost = (lambd/ (2 *m) ) * (np.sum(np.square(W1)) + np.sum(np.square(W2)) + np.sum(np.square(W3)) )
    
    cost = cross_entropy_cost + L2_regularization_cost
    
    return cost 

# Backward Prps with regularization, cost has changed so the gradients also should change
# before regularization dw1 = dw1, dw2 = dw2, dw3= dw3
# now dw1 = dw1 + (lambda /m) * w1  taken from d/dw(lambda/ 2*m)

# GRADED FUNCTION: backward_propagation_with_regularization

def backward_propagation_with_regularization(X, Y, cache, lambd):
    """
    Seeing the order dw1, db1 -> dZ1, dA1 -> [dw2,db2 -> dz2, dA2] -> dw2,db3->dz3,dA3]
    """
    
    m = X.shape[1]
    (Z1, A1, W1, b1, Z2, A2, W2, b2, Z3, A3, W3, b3) = cache
    
    dZ3 = A3 - Y
    

    dW3 = 1./m * np.dot(dZ3, A2.T) + (lambd /m )* W3
    db3 = 1. / m * np.sum(dZ3, axis=1, keepdims=True)
    
    
    
    
    dA2 = np.dot(W3.T, dZ3)
    dZ2 = np.multiply(dA2, np.int64(A2 > 0))
    
    dW2 = 1./m * np.dot(dZ2, A1.T) + (lambd / m) * W2
    db2 = 1. / m * np.sum(dZ2, axis=1, keepdims=True)
    
    dA1 = np.dot(W2.T, dZ2)
    dZ1 = np.multiply(dA1, np.int64(A1 > 0))
    
    dW1 = 1./m * np.dot(dZ1, X.T) + (lambd / m) * W1
    db1 = 1. / m * np.sum(dZ1, axis=1, keepdims=True)
    
    
    
    
    gradients = {"dZ3": dZ3, "dW3": dW3, "db3": db3,"dA2": dA2,
                 "dZ2": dZ2, "dW2": dW2, "db2": db2, "dA1": dA1, 
                 "dZ1": dZ1, "dW1": dW1, "db1": db1}
    
    return gradients


# Random dropout 

# GRADED FUNCTION: forward_propagation_with_dropout

def forward_propagation_with_dropout(X, parameters, keep_prob = 0.5):
    """
    Implements the forward propagation: LINEAR -> RELU + DROPOUT -> LINEAR -> RELU + DROPOUT -> LINEAR -> SIGMOID.
    1. create variable d^[1]
    """
    
    np.random.seed(1)
    
    # retrieve parameters
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]
    W3 = parameters["W3"]
    b3 = parameters["b3"]
    Z1 = np.dot(W1,X) + b1
    A1 = relu(Z1)
    
    D1 = np.random.rand(A1.shape[0], A1.shape[1])
    D1 = D1 < keep_prob.astype(int)
    A1 = A1 * D1 # which means by having D1 matrix of 1 and 0s it shuts off some neurons
    A1 = A1/keep_prob # for scaling purpose 
    
    Z2 = np.dot(W1, A1) +b2
    A2 = relu(Z2)
    D2 = np.randn(A2.shape[0], A2.shape[1])
    D2 = (D2 < keep_prob).astype(int)
    A2 = A2 * D2 # turns off
    A2 /= keep_prob # scale 
    
    
    Z3 = np.dot(W3, A2) + b3
    A3 = sigmoid(Z3)
    
    cache = (Z1, D1, A1, W1, b1, Z2, D2, A2, W2, b2, Z3, A3, W3, b3)

    
    return A3, cache


#Backward propagation with DropOut

# GRADED FUNCTION: backward_propagation_with_dropout

def backward_propagation_with_dropout(X, Y, cache, keep_prob):
    """
    
    """
    
    m = X.shape[1]
    (Z1, D1, A1, W1, b1, Z2, D2, A2, W2, b2, Z3, A3, W3, b3) = cache
    
    dZ3 = A3 - Y
    dW3 = 1./m * np.dot(dZ3, A2.T)
    db3 = 1./m * np.sum(dZ3, axis=1, keepdims=True)
    dA2 = np.dot(W3.T, dZ3)
    #(≈ 2 lines of code)
   
    dA2 = dA2 * D2    # applying mask     
    dA2 = dA2 / keep_prob # scale 
     
    # YOUR CODE ENDS HERE
    dZ2 = np.multiply(dA2, np.int64(A2 > 0))
    dW2 = 1./m * np.dot(dZ2, A1.T)
    db2 = 1./m * np.sum(dZ2, axis=1, keepdims=True)
    
    dA1 = np.dot(W2.T, dZ2)
    #(≈ 2 lines of code)
    # dA1 = # Step 1: Apply mask D1 to shut down the same neurons as during the forward propagation
    # dA1 = # Step 2: Scale the value of neurons that haven't been shut down
    dA1 = dA1 * D1     
    dA1 = dA1 / keep_prob
    
    # YOUR CODE ENDS HERE
    dZ1 = np.multiply(dA1, np.int64(A1 > 0))
    dW1 = 1./m * np.dot(dZ1, X.T)
    db1 = 1./m * np.sum(dZ1, axis=1, keepdims=True)
    
    gradients = {"dZ3": dZ3, "dW3": dW3, "db3": db3,"dA2": dA2,
                 "dZ2": dZ2, "dW2": dW2, "db2": db2, "dA1": dA1, 
                 "dZ1": dZ1, "dW1": dW1, "db1": db1}
    
    return gradients


# this is a training where you try to run predict the model, you do forward, drop, ,predict, backprop, loss, update repeat
# validation(DevSet) compare with correct label 
# testing is on new shit 