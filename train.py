import pandas as pd

from utils.config import *
from utils.utils import *
from modules.network import Network

net = Network(layer_sizes=layer_sizes)

training_data = pd.read_csv("data/train.csv").to_numpy()
test_data = pd.read_csv("data/test.csv").to_numpy()

# X_train: data, y_train: labels
X_train, y_train = training_data[:, 1:], training_data[:, 0]
X_test, y_test = test_data[:, 1:], test_data[:, 0]

# Convert labels to a list of target values
y_train_target_values = labels_to_target_values(y_train=y_train, num_labels=max_labels)

input_values = [0.3, 0.5]
net.set_parameters(weights_list=weights_list, biases_list=biases_lists, activations_list=activations_list)

result = net.forward_pass(input_values)
print(result)
softmax_result = softmax(result)
print(f"Softmax: {softmax_result}")
loss = calculate_loss(prediction_values=softmax_result, target_values=[1, 0])
print(f"{loss = }")


# 1 epoch: go trough all examples of a batch,
# and for each example calculate 1) forward pass, 2) bacward pass 
# and store desired changes in a list (for each neuron), sum 
# all those changes and add them to the weights, biases ... 
# (multiplied by learning rate)


# for epoch in range(num_epochs):
#     pass