SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
batch_size = 128
h = 0.00000001

layer_sizes = [784, 32, 10]
num_epochs = 3000
epoch_weight_ds = []
epoch_bias_ds = []

max_labels = 10
learning_rate = 0.005

# ACTIVATIONS
activations_dict = {
    "linear": lambda x: x,
    "relu": lambda x: max(0, x)
}