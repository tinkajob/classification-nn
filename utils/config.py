SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
batch_size = 64
h = 0.00000001

layer_sizes = [784, 10, 10] # <- real size[2, 3, 3, 2]
num_epochs = 10
epoch_weight_ds = []
epoch_bias_ds = []

max_labels = 10
learning_rate = 0.01

# ACTIVATIONS
activations_dict = {
    "linear": lambda x: x,
    "relu": lambda x: max(0, x)
}