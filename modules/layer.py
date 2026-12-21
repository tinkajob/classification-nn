import random
import numpy as np
from utils.config import h
from utils.utils import loss_derivative

class Layer:
    def __init__(self, activation, input_size:int, output_size:int):
        self.weights = [[random.uniform(-1, 1) for _ in range(input_size)] for _ in range(output_size)] # -> [neuron, input]
        self.biases = [random.uniform(-1, 1) for _ in range(output_size)]
        self.activation = activation if activation else (lambda x: x) # Leaky ReLU for hidden layers and linear for output layer
    
    def forward(self, inputs):
        """Returns a list of each neuron's computed value."""
        sums = []
        raw_sums = []
        for i in range(len(self.weights)):
            weights = self.weights[i]
            raw_sum = self.biases[i]
            for j in range(len(inputs)):
                raw_sum += inputs[j] * weights[j]
            sum = self.activation(raw_sum)
            sums.append(sum)
            raw_sums.append(raw_sum)
        return raw_sums, sums

    def set_params(self, weights, biases, activation):
        self.weights = weights
        self.biases = biases
        self.activation = activation

    def update(self, d_weights, d_biases, learning_rate):
        for i in range(len(self.biases)):
            self.biases[i] -= learning_rate * d_biases[i]

        for i in range(len(self.weights)):
            for j in range(len(self.weights[0])):
                self.weights[i][j] -= learning_rate * d_weights[j][i]