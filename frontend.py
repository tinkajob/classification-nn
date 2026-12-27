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

clear_button = Button(600, 530, 350, 55, color="dark", colors={"dark": (0, 150, 0), "light": (0, 200, 0), "pressed": (0, 175, 0)})
select_button = Button(x=SCREEN_WIDTH // 2 - 150, y=SCREEN_HEIGHT - 100, w=300, h=50, color="dark", colors={"dark": (50, 50, 50), "light": (125, 125, 125), "pressed": (100, 100, 100)})

dropdown = DropdownMenu(pos_tuple=pos_tuple, dimentions=size_tuple, items=folders)

select_text = Text("Select", "white", pg.font.Font(size=30), (482, 527))
clear_text = Text("Clear", "white", pg.font.Font(size=30), (772, 560))  
ui_text = Text("Models prediction: ", "white", pygame.font.Font(size=40), (750, 62))
prediction_text = Text("", "white", pg.font.Font(size=90), (910, 65))
nums_text = Text("0\n1\n2\n3\n4\n5\n6\n7\n8\n9", "white", pg.font.Font(size=48), (620, 140), center_position=False)

clock = pygame.time.Clock()

selection_objs = {
    "dropdown": dropdown,
    "confirm_button": select_button,
    "select_text": select_text
}
prediction_objs = {
    "canvas": canvas,
    "button": clear_button,
    "ui_text": ui_text,
    "prediction_text": prediction_text,
    "clear_text": clear_text,
    "nums_text": nums_text
}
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

        if select_button.is_clicked(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed):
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
        
        draw_scene(screen=screen, screen_type=screen_type, objs=selection_objs, events=events)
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

        if update_counter >= update_treshold:
            if max(inputs) > 0.0:
                predictions = net.forward_pass(inputs=inputs)
                prediction = predictions.index(max(predictions))
                update_counter = 0
            else:
                prediction = ""
                predictions = [0] * 10
        
            prediction_text.text = str(prediction)
            prediction_text.update()
        
        draw_scene(screen=screen, screen_type=screen_type, events=events, objs=prediction_objs, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed, predictions=predictions)
        pg.display.flip()

pg.quit()