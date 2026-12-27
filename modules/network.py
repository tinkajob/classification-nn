from modules.layer import Layer
from utils.utils import loss_derivative, softmax_derivative, softmax, relu_derivative, relu_layer_derivative

class Network:
    def __init__(self, layer_sizes:list):
        self.layers = [Layer(input_size=layer_sizes[i], output_size=layer_sizes[i + 1], activation=False, last_layer=(i == len(layer_sizes) - 2)) for i in range(len(layer_sizes) - 1)]

    def set_parameters(self, weights_list, biases_list, activations_list):
        for i, w, b, a in zip(range(len(self.layers)), weights_list, biases_list, activations_list):
            self.layers[i].set_params(weights=w, biases=b, activation=a)

    def get_parameters(self):
        weigths = []
        biases = []
        activations = []
        for layer in self.layers:
            w, b, a = layer.get_params()
            weigths.append(w)
            biases.append(b)
            activations.append(a)
        return weigths, biases, activations

    def forward_pass(self, inputs):
        # self.results has a layer for raw values and layer for activation values!
        self.results = [inputs]
        for layer in self.layers:
            raw_sum, activation_sum = layer.forward(self.results[-1])
            self.results.append(raw_sum)
            self.results.append(activation_sum)
        self.results[-1] = softmax(self.results[-1])
        return self.results[-1]

    def backward_pass(self, target_values:list):
        # BIAS DERIVATIVES ARE THE SAME AS OUTPUT VALUES DERIVATIVE!
        network_derivatives = []
        network_weight_derivatives = []
        network_bias_derivatives = []
        layer = self.layers[-1]

        # # ===== SOFTMAX VALUES =====
        # layer_derivatives = []
        # for i in range(len(layer.results)):
        #     neuron_value = self.results[-1][i]
        #     neuron_derivative = loss_derivative(neuron_value, target_values[i])
        #     layer_derivatives.append(neuron_derivative)
        # network_derivatives.insert(0, layer_derivatives)

        # # ===== OUTPUT VALUES =====
        # layer_derivatives = []
        # for i in range(len(layer.raw_results)):
        #     neuron_value = layer.raw_results[i]
        #     neuron_derivative = sum([softmax_derivative(self.results[-1], i=i, j=j) * network_derivatives[0][j] for j in range(len(network_derivatives[0]))])
        #     layer_derivatives.append(neuron_derivative)
        # network_derivatives.insert(0, layer_derivatives)
        # network_bias_derivatives.insert(0, layer_derivatives)

        # THIS REPLACES SOFTMAX VALUES AND OUTPUT VALUES
        layer = self.layers[-1]
        layer_derivatives = [p - t for p, t in zip(self.results[-1], target_values)]
        network_derivatives.insert(0, layer_derivatives)
        network_bias_derivatives.insert(0, layer_derivatives)

        # ===== WEIGTHS =====
        weight_derivatives = []
        for i in range(len(self.layers[-1].inputs)):
            neuron_value = self.layers[-1].inputs[i]
            neurons_weights_derivatives = []
            for j in range(len(network_derivatives[0])):
                neurons_weights_derivatives.append(neuron_value * network_derivatives[0][j])
            weight_derivatives.append(neurons_weights_derivatives)
        network_weight_derivatives.insert(0, weight_derivatives)

        for l in reversed(range(len(self.layers) - 1)):
            layer = self.layers[l]
            next_layer = self.layers[l + 1]

            # ===== ReLU VALUES =====
            layer_derivatives = []
            for i in range(len(layer.results)):
                neuron_value = layer.results[i]
                neuron_derivative = relu_layer_derivative(weights=next_layer.weights, last_layer_derivatives=network_derivatives[0], i=i)
                layer_derivatives.append(neuron_derivative)
            network_derivatives.insert(0, layer_derivatives)

            # ===== OUTPUT VALUES =====
            layer_derivatives = []
            for i in range(len(layer.raw_results)):
                neuron_value = layer.raw_results[i]
                neuron_derivative = relu_derivative(neuron_value) * network_derivatives[0][i]
                layer_derivatives.append(neuron_derivative)
            network_derivatives.insert(0, layer_derivatives)
            network_bias_derivatives.insert(0, layer_derivatives)

            # ===== WEIGHTS 2 =====
            weight_derivatives = []
            for i in range(len(layer.inputs)):
                neuron_value = layer.inputs[i]
                neurons_weights_derivatives = [neuron_value * network_derivatives[0][j] for j in range(len(network_derivatives[0]))]
                weight_derivatives.append(neurons_weights_derivatives)
            network_weight_derivatives.insert(0, weight_derivatives)

        return network_weight_derivatives, network_bias_derivatives

    def update(self, avg_weight_ds, avg_bias_ds, learning_rate:int):
        for i in range(len(self.layers)):
            layer = self.layers[i]
            layer.update(d_weights=avg_weight_ds[i], d_biases=avg_bias_ds[i], learning_rate=learning_rate)
