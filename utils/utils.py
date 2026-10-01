import pygame as pg

def draw_scene(screen, canvas, mouse_pos, mouse_pressed, button):
    pg.draw.rect(screen, (150, 150, 150), (15, 15, 570, 570), 5)
    for row in canvas.canvas:
        for pixel in row:
            pixel.draw(surface=screen, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
    button.draw(surface=screen)

