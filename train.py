import pandas as pd

from utils.config import *
from modules.network import Network

net = Network(layer_sizes=layer_sizes)

training_data = pd.read_csv("data/train.csv").to_numpy()
test_data = pd.read_csv("data/test.csv").to_numpy()

X_train, y_train = training_data[:, 1:], training_data[:, 0]
X_test, y_test = test_data[:, 1:], test_data[:, 0]

# Convert labels to target values!

for epoch in range(num_epochs):
    pass