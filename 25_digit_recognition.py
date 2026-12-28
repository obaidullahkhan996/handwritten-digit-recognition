import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()

X = digits.data
y = digits.target

print("Total images:", len(X))
print("Image shape:", digits.images[0].shape)
print("First label:", y[0])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# Simple explanation:
# - float32 stores image pixel values.
# - long stores digit labels.
# - torch.tensor() converts data into PyTorch tensors.

# Step 5 — Build our neural network 

class DigitModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


model = DigitModel()

print(model)


# Understand the architecture:
# - 64 = 8 × 8 image pixels.
# - 128 = Hidden layer neurons.
# - ReLU = Activation function.
# - 10 = Ten possible digits (0–9).


# Step 6 — Define loss function and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)
# Simple explanation:
# - CrossEntropyLoss() measures how wrong the model's predictions are.
# - Adam updates the model's weights to improve predictions.
# - lr=0.001 controls the learning speed.


# Step 7 — Train our model

epochs = 50

for epoch in range(epochs):

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# Step 8 — Evaluate our model
model.eval()

with torch.no_grad():
    predictions = model(X_test)

    predicted_labels = torch.argmax(predictions, dim=1)

    accuracy = (predicted_labels == y_test).float().mean()

print("Test Accuracy:", accuracy.item() * 100, "%")        

# Step 9 — Test individual predictions
for i in range(5):
    print(
        "Actual:", y_test[i].item(),
        "| Predicted:", predicted_labels[i].item()
    )