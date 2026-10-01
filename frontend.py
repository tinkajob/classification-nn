import numpy as np
import pygame as pg
import random
from modules.layer import Layer
from modules.ui import *
from utils.utils import *
from utils.config import *

pg.init()
screen = pg.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pg.display.set_caption("MNIST Digits Prediction Using Neural Network")

# =========== OBJS ==========
canvas = Canvas(size=size, pixel_size=pixel_size, start_x=start_x, start_y=start_y)
button = Button(600, 500, 100, 70, (0, 125, 0))
# =========== OBJS ==========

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




    # Draw image
    draw_scene(screen=screen, canvas=canvas, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed, button=button)

    # DEBUG
    # print(f"PIXELS: {sum(get_pixel_values(canvas=canvas)) / 784}")
    # print(f"BUTTON: {button.was_clicked(mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)}")

    pg.display.flip()

pg.quit()