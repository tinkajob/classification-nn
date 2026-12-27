SCREEN_WIDTH, SCREEN_HEIGHT = 965, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
update_treshold = 0.02
h = 0.0000000000001

epoch_weight_ds = []
epoch_bias_ds = [] 

size_tuple = (300, 68)
pos_tuple = [SCREEN_WIDTH // 2 - size_tuple[0] // 2, 100]

# ACTIVATIONS
activations_dict = {
    "linear": lambda x: x,
    "relu": lambda x: max(0, x)
}

max_models_available = 5