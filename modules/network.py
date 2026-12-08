from modules.layer import Layer
from utils.config import activations_list

class Network:
    def __init__(self, layer_sizes:list):
        self.layers = [Layer(activation=activations_list[i - 1], input_size=i, output_size=i + 1) for i in layer_sizes[:-1]]

    def set_parameters(self, weights_list, biases_list, activations_list):
        for i, w, b, a in zip(range(len(self.layers)), weights_list, biases_list, activations_list):
            self.layers[i].set_params(weights=w, biases=b, activation=a)

    def forward_pass(self, inputs):
        result = inputs
        for layer in self.layers:
            result = layer.forward(result)
        return result