
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# 1. Set random seed
torch.manual_seed(42)
np.random.seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. Load breast cancer dataset
data = load_breast_cancer()

X = data.data.astype(np.float32)
y = data.target.astype(np.int64)

# 3. Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train).astype(np.float32)
X_val = scaler.transform(X_val).astype(np.float32)


# 5. Create custom Dataset
class CancerDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_dataset = CancerDataset(X_train, y_train)
val_dataset = CancerDataset(X_val, y_val)


# 6. Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# 7. Build MLP model
class MLP(nn.Module):

    def __init__(self, input_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 27),
            nn.BatchNorm1d(27),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(27, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP(X_train.shape[1]).to(device)

# Print parameter count
total_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Total Parameters:", total_params)


# 8. Loss function and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# 9. Training and validation functions
def train_one_epoch(model, loader):

    model.train()
    running_loss = 0.0

    for inputs, labels in loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    return running_loss / len(loader.dataset)


def validate(model, loader):

    model.eval()

    correct = 0
    total = 0
    running_loss = 0.0

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            running_loss += loss.item() * inputs.size(0)

    accuracy = correct / total
    avg_loss = running_loss / total

    return avg_loss, accuracy


# 10. Training loop with early stopping
epochs = 40
patience = 8

best_val_accuracy = 0.0
best_epoch = 0
counter = 0

best_model_state = copy.deepcopy(model.state_dict())

for epoch in range(epochs):

    train_loss = train_one_epoch(model, train_loader)

    val_loss, val_accuracy = validate(model, val_loader)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1

        best_model_state = copy.deepcopy(model.state_dict())

        counter = 0

    else:

        counter += 1

    if counter >= patience:

        print("Early stopping triggered!")
        break


# 11. Load best model
model.load_state_dict(best_model_state)

print("\nBest Validation Accuracy:",
      round(best_val_accuracy, 4))

print("Best Epoch:", best_epoch)


# 12. Save model state_dict
torch.save(
    model.state_dict(),
    "best_cancer_model.pth"
)

print("\nModel saved successfully!")


# 13. Reload model into a new instance
new_model = MLP(X_train.shape[1]).to(device)

new_model.load_state_dict(
    torch.load(
        "best_cancer_model.pth",
        map_location=device,
        weights_only=True
    )
)

new_model.eval()


# 14. Check identical accuracy
_, original_accuracy = validate(model, val_loader)
_, reloaded_accuracy = validate(new_model, val_loader)

print("Original Model Accuracy:",
      round(original_accuracy, 4))

print("Reloaded Model Accuracy:",
      round(reloaded_accuracy, 4))

print(
    "Accuracy Identical:",
    original_accuracy == reloaded_accuracy
)


# 15. Compare with Scikit-learn Logistic Regression
logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

sklearn_predictions = logistic_model.predict(X_val)

sklearn_accuracy = accuracy_score(
    y_val,
    sklearn_predictions
)

print("\nScikit-learn Logistic Regression Accuracy:",
      round(sklearn_accuracy, 4))

print("PyTorch MLP Accuracy:",
      round(best_val_accuracy, 4))
