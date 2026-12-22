SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
batch_size = 1
h = 0.001

layer_sizes = [2, 3, 3, 2] #[784, 10, 10] <- real size
num_epochs = 200
epoch_weight_ds = []
epoch_bias_ds = []

max_labels = 10
learning_rate = 0.01

# ===== TEMP =====
weights_list = [ # Number of lists = num of neurons in current layer, number of items inside = number of neurons in previous layer
    [[0.2, -0.2], [-0.2, 0.2], [-0.2, -0.2]], 
    [[0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5]], 
    [[-0.8, 0.8, 0.8], [0.8, -0.8, 0.8]]
]

biases_lists = [
    [0] * 3,
    [0] * 3, 
    [0] * 2
]

activations_list = [
    lambda x:max(0, x), 
    lambda x:max(0, x), 
    lambda x:x
]