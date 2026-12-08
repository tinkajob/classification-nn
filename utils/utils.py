import pygame as pg
import json
import math

def load_json(path):
    with open(path) as file:
        return json.load(file)

def draw_scene(screen, canvas, mouse_pos, mouse_pressed, button):
    pg.draw.rect(screen, (150, 150, 150), (15, 15, 570, 570), 5)
    for row in canvas.canvas:
        for pixel in row:
            pixel.draw(surface=screen, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
    button.draw(surface=screen)

def calculate_loss(prediction_values:list, target_values:list):
    """Returns the loss value"""
    loss = 0
    for p, t in zip(prediction_values, target_values):
        loss -= t * math.log(p)
    return loss


def softmax(values):
    results = []
    for i in range(len(values)):
        results.append(math.exp(values[i]))
    
    summed = sum(results)
    for i in range(len(results)):
        results[i] = results[i] / summed
    return results

def labels_to_target_values(y_train, num_labels):
    target_values = []
    for label in y_train:
        target_values.append([1 if label == i else 0 for i in range(num_labels)])
    return target_values