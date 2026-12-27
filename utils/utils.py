import pygame as pg
import numpy as np
import json, math, os
from datetime import datetime
from pathlib import Path
from scipy.ndimage import rotate, shift
from utils.config import h

def load_json(path):
    with open(path) as file:
        return json.load(file)

def get_training_paramters():
    params = load_json("parameters.json")
    return params["layer_sizes"], params["num_epochs"], params["batch_size"], params["max_labels"], params["learning_rate"], params["learning_rate_decay"], params["input_augmentation"]

def save_model(parameters):
    timestamp = datetime.now().isoformat(timespec="seconds").replace(":", "-")
    name = f"model-{timestamp}"
    path = os.path.join("models", name)
    os.makedirs(path, exist_ok=False)
    
    with open(os.path.join(path, "parameters.json"), "w") as f:
        json.dump(parameters, f)

def draw_scene(screen, screen_type, objs:list, events, mouse_pos = (0, 0), mouse_pressed = False, predictions=[0] * 10):
    screen.fill((0, 0, 0))

    if screen_type == "model selection":
        objs["confirm_button"].draw(surface=screen)
        objs["select_text"].draw(surface=screen)
        dropdown = objs["dropdown"]
        dropdown.draw(screen=screen, events=events)

    elif screen_type == "predicting":
        objs["canvas"].draw(surface=screen, mouse_pos=mouse_pos, mouse_pressed=mouse_pressed)
        objs["button"].draw(surface=screen)
        objs["ui_text"].draw(surface=screen)
        objs["prediction_text"].draw(surface=screen)
        pg.draw.rect(surface=screen, color=(150, 150, 150), rect=(600, 15, 350, 90), width=5, border_radius=15)
        objs["clear_text"].draw(surface=screen)
        pg.draw.rect(surface=screen, color=(150, 150, 150), rect=(600, 120, 350, 395), width=5, border_radius=15)
        objs["nums_text"].draw(surface=screen)
        for i in range(10):
            pg.draw.rect(surface=screen, color=(90, 90, 90), rect=(645, 142 + 36 * i, 290 * predictions[i], 28), border_radius=5)

def calculate_loss(prediction_values:list, target_values:list):
    """Returns the loss value"""
    loss = 0
    for p, t in zip(prediction_values, target_values):
        loss -= t * math.log(p + h)
    return loss

def softmax(values):
    m = max(values)
    results = [math.exp(v - m) for v in values]
    summed = sum(results)
    return [r / summed for r in results]

def labels_to_target_values(y_train, num_labels):
    target_values = []
    for label in y_train:
        target_values.append([1 if label == i else 0 for i in range(num_labels)])
    return target_values

# ===== DERIVATIVES =====
def loss_derivative(prediction, target): 
    return (target * (-1)) / (prediction + 0.00000000001) # The sign tells if loss will increase (+) or decrease (-) when increasing prediction

def softmax_derivative(post_activations, i, j):
    same_row = i == j
    return post_activations[i] * (1 - post_activations[i]) if same_row else -post_activations[i] * post_activations[j]

def relu_derivative(value):
    return 1 if value > 0 else 0

def relu_layer_derivative(weights, last_layer_derivatives, i):
    return sum([weights[j][i] * last_layer_derivatives[j] for j in range(len(last_layer_derivatives))])

def average_derivatives(weights, biases):
    n = len(weights)                      # number of samples, so batch_size isn't needed

    # zeros with the shape of ONE sample
    avg_w = [[[0.0 for _ in row] for row in layer] for layer in weights[0]]
    avg_b = [[0.0 for _ in layer] for layer in biases[0]]
    
    for s in range(n):
        network = weights[s]
        for l in range(len(network)): # 2D
            layer = network[l]
            for i in range(len(layer)):
                input = layer[i]
                for j in range(len(input)):
                    avg_w[l][i][j] += weights[s][l][i][j] / n
            
            for b in range(len(avg_b[l])):
                avg_b[l][b] += biases[s][l][b] / n

    return avg_w, avg_b
# ===== DERIVATIVES =====

def convert_pixel_values(data:list):
    return [[pixel / 255 for pixel in sample] for sample in data]

def get_folders(path):
    """Lists all folders in given directory."""
    folders = []
    for p in Path(path).iterdir():
        if p.is_dir():
            folders.append(p.name)
    return sorted(folders)

def augment_input(input, max_shift=3, max_rotate=10):
    img = np.array(input).reshape(28, 28)

    angle = np.random.uniform(-max_rotate, max_rotate)
    img = rotate(img, angle, reshape=False, order=1, mode="constant", cval=0.0)
    
    dx, dy = np.random.uniform(-max_shift, max_shift, size=2)
    img = shift(img, (dx, dy), order=1, mode="constant", cval=0.0)

    return img.flatten().tolist()

def test_accuracy(batch, net):
    accuracies = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    examples = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    for inputs, targets in batch:
        pred = net.forward_pass(inputs=inputs)
        i = targets.index(max(targets))
        examples[i] += 1
        if pred.index(max(pred)) == i:
            accuracies[i] += 1
    accuracy = sum(accuracies) / len(batch)
    accuracies = [round(x * 100 / y, 2) if y else 0.0 for x, y in zip(accuracies, examples)]
    return accuracy, accuracies

