SCREEN_WIDTH, SCREEN_HEIGHT = 1200, 600
WINDOW_OPEN = True
pixel_size, start_x, start_y = 20, 20, 20
grid_size = 28
batch_size = 1
h = 0.001

layer_sizes = [2, 3, 3, 2] #[784, 10, 10] <- real size
num_epochs = 1000
epoch_weight_ds = []
epoch_bias_ds = []

max_labels = 10
learning_rate = 0.01