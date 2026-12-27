import pandas as pd
import random, os

from utils.config import *
from utils.utils import *
from modules.network import Network

print("===== LOADING PROGRAM =====")
layer_sizes, num_epochs, batch_size, max_labels, lr, lr_decay = get_training_paramters()
net = Network(layer_sizes=layer_sizes)

training_data = pd.read_csv(os.path.join("data", "train.csv")).to_numpy()
test_data = pd.read_csv(os.path.join("data", "test.csv")).to_numpy()

# X_train: data, y_train: labels
X_train, y_train = training_data[:, 1:], training_data[:, 0]
X_test, y_test = test_data[:, 1:], test_data[:, 0]
X_train = convert_pixel_values(data=X_train)
X_test = convert_pixel_values(data=X_test)

# Convert labels to a list of target values
y_train_target_values = labels_to_target_values(y_train=y_train, num_labels=max_labels)
y_test_target_values = labels_to_target_values(y_train=y_test, num_labels=max_labels)
training_pairs = [(inputs, targets) for inputs, targets in zip(X_train, y_train_target_values)]
testing_pairs = [(inputs, targets) for inputs, targets in zip(X_test, y_test_target_values)]

width = len(str(num_epochs - 1))
avg_losses = [math.log(max_labels)] * 25

test_examples = 2000
test_batch = [testing_pairs[random.randint(0, len(testing_pairs) - 1)] for _ in range(test_examples)]

print("===== STARTING TRAINING =====")

for epoch in range(num_epochs):
    epoch_weight_ds = []
    epoch_bias_ds = []
    avg_loss = 0
    lr *= lr_decay

    batch = [training_pairs[random.randint(0, len(training_pairs) - 1)] for _ in range(batch_size)]
    batch = [(augment_input(x), t) for x, t in batch]

    for input_values, target_values in batch:
        softmax_result = net.forward_pass(input_values)
        loss = calculate_loss(prediction_values=softmax_result, target_values=target_values)
        avg_loss += loss
        weight_ds, bias_ds = net.backward_pass(target_values=target_values)
        epoch_weight_ds.append(weight_ds)
        epoch_bias_ds.append(bias_ds)
    avg_weight_ds, avg_bias_ds = average_derivatives(weights=epoch_weight_ds, biases=epoch_bias_ds)
    net.update(avg_weight_ds, avg_bias_ds, learning_rate=lr)
    
    avg_loss /= len(batch)
    avg_losses[epoch % 25] = avg_loss

    if epoch % 250 == 0 or epoch == num_epochs - 1:
            accuracies = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            examples = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            for inputs, targets in test_batch:
                pred = net.forward_pass(inputs=inputs)
                i = targets.index(max(targets))
                examples[i] += 1
                if pred.index(max(pred)) == i:
                    accuracies[i] += 1
            accuracy = sum(accuracies) / test_examples
            accuracies = [round(x * 100 / y, 2) if y else 0.0 for x, y in zip(accuracies, examples)]
            print(f"\nACCURACY ({epoch}): {accuracy * 100:.1f}% {accuracies}\n")
    print(f"EPOCH {epoch:0{width}d}, average loss: {avg_loss:.4f} ({sum(avg_losses) / 25:.4f})")

print("===== SAVING MODEL ====")
weights, biases, activations = net.get_parameters()
save_model(parameters=[layer_sizes, weights, biases, activations])
# training_parameters: learning rate, num_epochs, batch_size

# TODO
# why doesnt accuracy go over 90% ?