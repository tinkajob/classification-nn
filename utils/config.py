SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
h = 0.0000000000001

epoch_weight_ds = []
epoch_bias_ds = [] 

# layer_sizes = [784, 20, 20, 10]
# num_epochs = 500
# batch_size = 128
# max_labels = 10
# lr = 0.1
#laerning_rate_decay = 0.994

size_tuple = (300, 100)
pos_tuple = [SCREEN_WIDTH // 2 - size_tuple[0] // 2, 100]

# ACTIVATIONS
activations_dict = {
    "linear": lambda x: x,
    "relu": lambda x: max(0, x)
}

max_models_available = 5