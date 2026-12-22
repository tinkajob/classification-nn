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
# batch = [(inputs, targets) for inputs, targets in zip(X_train, y_train_target_values)]

# ===== TEMP =====
input_values = [[1, 0], [0, 1]]
target_values = [[1, 0], [0, 1]]
batch = [(inputs, targets) for inputs, targets in zip(input_values, target_values)]
# ===== TEMP =====

for epoch in range(num_epochs):
    epoch_weight_ds = []
    epoch_bias_ds = []
    avg_loss = 0

    print(f"EPOCH {epoch}")
    for input_values, target_values in batch:
        softmax_result = net.forward_pass(input_values)
        loss = calculate_loss(prediction_values=softmax_result, target_values=target_values)
        avg_loss += loss
        weight_ds, bias_ds = net.backward_pass(target_values=target_values)
        epoch_weight_ds.append(weight_ds)
        epoch_bias_ds.append(bias_ds)
        avg_weight_ds, avg_bias_ds = average_derivatives(weights=epoch_weight_ds, biases=epoch_bias_ds)
        net.update(avg_weight_ds, avg_bias_ds)
    avg_loss /= len(batch)
    print(f"Average loss: {avg_loss}\n")