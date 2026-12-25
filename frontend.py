import pygame as pg
from modules.ui import *
from utils.utils import *
from utils.config import *
from modules.network import Network

pg.init()
screen = pg.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pg.display.set_caption("MNIST Digits Prediction Using Neural Network")

folders = get_folders(os.path.join("models"))
if len(folders) > max_models_available:
    folders = folders[-5:]

# =========== OBJS ==========
canvas = Canvas(size=grid_size, pixel_size=pixel_size, start_x=start_x, start_y=start_y)
clear_button = Button(600, 500, 100, 70, (0, 125, 0))
confirm_button = Button(x=SCREEN_WIDTH // 2 - 50, y=SCREEN_HEIGHT - 100, w=100, h=50, color=(70, 70, 70))
dropdown = DropdownMenu(pos_tuple=pos_tuple, dimentions=size_tuple, items=folders)
clock = pygame.time.Clock()
# =========== OBJS ==========

clock.tick()
while WINDOW_OPEN:
    model_selection = True
    screen_type = "model selection"
    while model_selection:
        events = pg.event.get()
        for event in events:
            # Handle closing the window
            if event.type == pg.QUIT:
                WINDOW_OPEN = False
                model_selection = False
                break

        mouse_pos = pg.mouse.get_pos()
        mouse_pressed = pg.mouse.get_pressed()[0]

        dropdown.handle_highliting(events=events)

        if confirm_button.is_clicked(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed):
            selected_model = dropdown.get_selection()
            parameters = load_json(os.path.join("models", selected_model, "parameters.json"))
            network_size = parameters[0]
            weights = parameters[1]
            biases = parameters[2]
            activations = parameters[3]

            net = Network(network_size)
            net.set_parameters(weights_list=weights, biases_list=biases, activations_list=activations)
            
            model_selection = False
            predicting = True
        
        draw_scene(screen=screen, screen_type=screen_type, objs={"dropdown": dropdown, "confirm_button": confirm_button}, events=events)
        pg.display.flip()

    screen_type = "predicting"
    update_counter = 0
    while predicting:
        delta_time = clock.tick(60) / 1000.0
        update_counter += delta_time

        events = pg.event.get()
        for event in events:
            # Handle closing the window
            if event.type == pg.QUIT:
                WINDOW_OPEN = False
                predicting = False
                break

        mouse_pos = pg.mouse.get_pos()
        mouse_pressed = pg.mouse.get_pressed()[0]

        if clear_button.is_clicked(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed):
            canvas.clear()

        inputs = []
        for row in canvas.canvas:
            for pixel in row:
                inputs.append(pixel.get_brightness())

        predictions = net.forward_pass(inputs=inputs)
        prediction = predictions.index(max(predictions))


        if update_counter >= 0.2:
            print(f"Models quess: {prediction}")
            update_counter = 0

        # Draw image
        draw_scene(screen=screen, screen_type=screen_type, events=events, objs={"canvas": canvas, "button": clear_button}, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
        pg.display.flip()

pg.quit()

# TODO
# implement graphical visualisation of predictions and make it nicer