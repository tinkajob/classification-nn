from modules.layer import Layer
from utils.config import activations_list, learning_rate
from utils.utils import loss_derivative, softmax_derivative, softmax, relu_derivative

class Network:
    def __init__(self, layer_sizes:list):
        self.layers = [Layer(activation=activations_list[i - 1], input_size=i, output_size=i + 1) for i in layer_sizes[:-1]]

    def set_parameters(self, weights_list, biases_list, activations_list):
        for i, w, b, a in zip(range(len(self.layers)), weights_list, biases_list, activations_list):
            self.layers[i].set_params(weights=w, biases=b, activation=a)

    def forward_pass(self, inputs):
        # self.results has a layer for raw values and layer for activation values!
        self.results = [inputs]
        for layer in self.layers:
            raw_sum, activation_sum = layer.forward(self.results[-1]) # That max is to prevent index out of bounds in the first iteration of the loop
            self.results.append(raw_sum)
            self.results.append(activation_sum)
        self.results[-1] = softmax(self.results[-1])
        return self.results[-1]

    def backward_pass(self, target_values:list):
        # BIAS DERIVATIVES ARE THE SAME AS OUTPUT VALUES DERIVATIVE!
        network_derivatives = []

        # ===== SOFTMAX VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-1])):
            neuron_value = self.results[-1][i]
            layer_derivatives.append(loss_derivative(neuron_value, target_values[i]))
        network_derivatives.insert(0, layer_derivatives)

        # ===== OUTPUT VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-2])):
            neuron_value = self.results[-2][i]
            neuron_derivative = 0
            for j in range(len(network_derivatives[0])):
                d = network_derivatives[0][j]
                neuron_derivative += d * (softmax_derivative(self.results[-1], i=i, j=j)) # in the braces is the derivative of neurons pre-activation value with respect to post-activation value
            layer_derivatives.append(neuron_derivative)
        network_derivatives.insert(0, layer_derivatives)

        # ===== WEIGTHS 1 =====
        network_weight_derivatives = []
        weight_derivatives = []
        ds = network_derivatives[0]
        for i in range(len(self.layers[-1].weights[0])):
            input = self.results[-3][i]
            neurons_weights_derivatives = []
            for j in range(len(self.layers[-1].biases)):
                neurons_weights_derivatives.append(input * ds[j])
            weight_derivatives.append(neurons_weights_derivatives)
        network_weight_derivatives.insert(0, weight_derivatives)

        # ===== ReLU VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-3])):
            neuron_value = self.results[-3][i]
            neuron_derivative = 0
            for j in range(len(network_derivatives[0])):
                weight = self.layers[-1].weights[j][i]
                neuron_derivative += weight * network_derivatives[0][j]
            layer_derivatives.append(neuron_derivative)
        network_derivatives.insert(0, layer_derivatives)

        # ===== OUTPUT VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-4])):
            neuron_value = self.results[-4][i]
            d = network_derivatives[0][i]
            layer_derivatives.append(d * relu_derivative(neuron_value))
        network_derivatives.insert(0, layer_derivatives)

        # ===== WEIGHTS 2 =====
        weight_derivatives = []
        for i in range(len(self.results[-5])):
            input = self.results[-5][i]
            neurons_weights_derivatives = []
            for j in range(len(self.layers[-2].biases)):
                d = network_derivatives[0][j]
                neurons_weights_derivatives.append(input * d)
            weight_derivatives.append(neurons_weights_derivatives)
        network_weight_derivatives.insert(0, weight_derivatives)

        # ===== ReLU VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-5])):
            input = self.results[-5][i]
            neuron_derivative = 0
            for j in range(len(network_derivatives[0])):
                weight = self.layers[-2].weights[j][i]
                neuron_derivative += weight * network_derivatives[0][j]
            layer_derivatives.append(neuron_derivative)
        network_derivatives.insert(0, layer_derivatives)

        # ===== OUTPUT VALUES =====
        layer_derivatives = []
        for i in range(len(self.results[-6])):
            input = self.results[-6][i]
            d = network_derivatives[0][i]
            layer_derivatives.append(relu_derivative(input) * d)
        network_derivatives.insert(0, layer_derivatives)

        # ===== WEIGHTS 3 =====
        weight_derivatives = []
        for i in range(len(self.results[-7])):
            input = self.results[-7][i]
            neurons_weights_derivatives = []
            for j in range(len(network_derivatives[0])):
                d = network_derivatives[0][j]
                neurons_weights_derivatives.append(input * d)
            weight_derivatives.append(neurons_weights_derivatives)
        network_weight_derivatives.insert(0, weight_derivatives)
        # WORKS UP TO HERE!

        # Now that all derivatives are computed, we update the weights and biases
        for i in range(len(self.layers)):
            layer = self.layers[i]
            d_weights = network_weight_derivatives[i]
            d_biases = network_derivatives[(2 * i) + 1]
            layer.update(d_weights=d_weights, d_biases=d_biases, learning_rate=learning_rate)
