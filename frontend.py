import pygame as pg
from modules.ui import *
from utils.utils import *
from utils.config import *
from modules.network import Network

pg.init()
screen = pg.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pg.display.set_caption("MNIST Digits Prediction Using Neural Network")

# =========== OBJS ==========
canvas = Canvas(size=grid_size, pixel_size=pixel_size, start_x=start_x, start_y=start_y)
button = Button(600, 500, 100, 70, (0, 125, 0))
# =========== OBJS ==========

# list available models
folders = get_folders(os.path.join("models"))
print("===== MODELS AVAILABLE =====")
for folder in folders:
    print(f"  {folder}")
print("===== MODELS AVAILABLE =====\n")

selected_model = input("Please select a model: ")
if selected_model not in folders:
    selected_model = folders[-1]
    print(f"Automatically selected model: {selected_model}")

parameters = load_json(os.path.join("models", selected_model, "parameters.json"))
network_size = parameters[0]
weights = parameters[1]
biases = parameters[2]
activations = parameters[3]

net = Network(network_size)
net.set_parameters(weights_list=weights, biases_list=biases, activations_list=activations)




while WINDOW_OPEN:

    events = pg.event.get()
    for event in events:
        # Handle closing the window
        if event.type == pg.QUIT:
            WINDOW_OPEN = False

    mouse_pos = pg.mouse.get_pos()
    mouse_pressed = pg.mouse.get_pressed()[0]

    if button.was_clicked(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed):
        canvas.clear()

    inputs = []
    for row in canvas.canvas:
        for pixel in row:
            inputs.append(pixel.get_brightness())

    predictions = net.forward_pass(inputs=inputs)
    prediction = predictions.index(max(predictions))
    print(f"Models quess: {prediction}")

    # Draw image
    draw_scene(screen=screen, canvas=canvas, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed, button=button)
    pg.display.flip()

pg.quit()