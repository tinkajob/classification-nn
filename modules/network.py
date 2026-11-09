from modules.layer import Layer

class Network:
    def __init__(self, layer_sizes:list):
        layer_sizes.insert(0, 1)
        self.layers = [Layer(input_size=i, output_size=i + 1) for i in layer_sizes[:-1]]