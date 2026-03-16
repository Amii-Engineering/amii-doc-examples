import random
import os
import socket

import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data import DistributedSampler
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np


NUM_EPOCHS = 10

def setup_comm(rank, local_rank, world_size):
    backend = "nccl"
    dist.init_process_group(backend, rank=rank, world_size=world_size, device_id=torch.device(f"cuda:{local_rank}"))

def main(rank, local_rank, world_size):
    seed = rank
    print(f"Using seed: {seed}")

    """Sets the seed for all components to ensure reproducibility."""

    # 1. Python's built-in random module
    random.seed(seed)

    # 2. NumPy's random number generator
    np.random.seed(seed)

    # 3. PyTorch's CPU RNG
    torch.manual_seed(seed)

    # --- 1. Device Setup ---
    assert torch.cuda.is_available()

    gpu_count = torch.cuda.device_count()
    assert gpu_count > local_rank, f"Local rank {local_rank} exceeds available GPUs {gpu_count}"

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    print(f"Device: {device}")

    # Sets the seed for all devices (if you have multiple GPUs)
    torch.cuda.manual_seed_all(seed) 
    
    # CUDNN Configuration (Important for determinism)
    # Setting these two flags is essential for achieving true reproducibility, 
    # as it disables non-deterministic algorithms (like some convolutional routines).
    # Note: This can sometimes slightly reduce performance.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # --- 2. Load and Preprocess Real Data ---
    # Load the dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    # Split data into training and testing sets
    # X_train has 455 samples, enough for eureka with 5 nodes
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features (Standardization is crucial for neural networks)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert to PyTorch Tensors
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1) # [N] -> [N, 1]

    # Create DataLoader
    batch_size = 8
    train_data = TensorDataset(X_train_tensor, y_train_tensor)
    distributed_sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank)
    train_loader = DataLoader(train_data, batch_size=batch_size, sampler=distributed_sampler, drop_last=True)

    # Instantiate the model and MOVE IT TO THE GPU
    model = CancerClassifier().to(device)
    model = DDP(model, device_ids=[local_rank])
    # --- 4. Define Loss and Optimizer ---
    # BCELoss is suitable for binary classification with a Sigmoid output
    criterion = nn.BCELoss() 
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining model with ddp for {NUM_EPOCHS} epochs on {device}...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        distributed_sampler.set_epoch(epoch)
        print(f"Epoch: {epoch}")
        print("===============================================")

        for batch_idx, (data, target) in enumerate(train_loader):
            # 1. CRITICAL: Move data batches to the GPU/device
            data, target = data.to(device), target.to(device)

            # 2. Reset gradients
            optimizer.zero_grad()

            # 3. Forward pass
            output = model(data)

            # 4. Calculate loss
            loss = criterion(output, target)
            total_loss += loss.item()

            # 5. Backward pass and optimization
            loss.backward()
            optimizer.step()

        avg_loss = total_loss / len(train_loader)
        if rank == 0:
            print(f"batch count: {batch_idx + 1}\n")
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Loss: {avg_loss:.4f}")

    if rank == 0:
        torch.save(model.module.state_dict(), "cancer_classifier.pth")
        print("Model saved to cancer_classifier.pth")

    dist.destroy_process_group()
    if rank == 0:
        print("Training complete.")


class CancerClassifier(nn.Module):
    def __init__(self):
        super(CancerClassifier, self).__init__()
        # The dataset has 30 features (mean radius, texture, etc.)
        INPUT_FEATURES = 30
        HIDDEN_UNITS = 1024
        OUTPUT_FEATURES = 1 # For binary classification

        self.net = nn.Sequential(
            nn.Linear(INPUT_FEATURES, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, OUTPUT_FEATURES),
            nn.Sigmoid() # Sigmoid for binary classification output (0 to 1)
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":
    # 1. Get process information from environment variables
    # This is handled by torchrun/slurm/etc.
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    print(f"Global Rank: {rank}, Local Rank: {local_rank}")
    hostname = socket.gethostname()
    print(f"Hostname: {hostname}")
    setup_comm(rank=rank, local_rank=local_rank, world_size=world_size)

    main(rank=rank, local_rank=local_rank, world_size=world_size)