import random, math
from utils.config import activations_dict

class Layer:
    def __init__(self, input_size:int, output_size:int, activation=False, last_layer=False):
        self.weights = [[random.uniform(-math.sqrt(2 / input_size), math.sqrt(2 / input_size)) for _ in range(input_size)] for _ in range(output_size)] # -> [neuron, input]
        self.biases =  [0] * output_size
        self.activation_type = activation if activation else ("linear" if last_layer else "relu")# Leaky ReLU for hidden layers and linear for output layer
        self.activation = activations_dict[self.activation_type]
        self.results = []
        self.raw_results = []
        self.inputs = []
    
    def forward(self, inputs):
        """Returns a list of each neuron's computed value."""
        sums = []
        raw_sums = []
        for i in range(len(self.weights)):
            weights = self.weights[i]
            raw_sum = self.biases[i]
            for j in range(len(inputs)):
                raw_sum += inputs[j] * weights[j]
            activation_sum = self.activation(raw_sum)
            sums.append(activation_sum)
            raw_sums.append(raw_sum)
        self.results = sums
        self.raw_results = raw_sums
        self.inputs = inputs
        return raw_sums, sums

    def set_params(self, weights, biases, activation):
        self.weights = weights
        self.biases = biases
        self.activation = activations_dict[activation]

    def get_params(self):
        return self.weights, self.biases, self.activation_type

    def update(self, d_weights, d_biases, learning_rate):
        for i in range(len(self.biases)):
            self.biases[i] -= learning_rate * d_biases[i]

        for i in range(len(self.weights)):
            for j in range(len(self.weights[0])):
                self.weights[i][j] -= learning_rate * d_weights[j][i]