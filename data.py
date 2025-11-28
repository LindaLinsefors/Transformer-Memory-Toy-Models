# This notebook generates datasets for train.py

# %%
import numpy as np
import os

seed = 42
vocab_size = 256
num_facts = 2**20
input_length = 3

#Set random seed for reproducibility
rng = np.random.default_rng(seed)

# Generate random inputs
inputs = rng.integers(0, vocab_size, size=(num_facts, input_length))

# Remove duplicates
idx = np.lexsort([inputs[:, i] for i in range(input_length)])
inputs = inputs[idx]
not_duplicate = np.ones(num_facts, dtype=bool)
not_duplicate[1:] = np.any(inputs[0:-1] != inputs[1:], axis=1)
inputs = inputs[not_duplicate]

# Reshuffle after removing duplicates
rng.shuffle(inputs)

# Generate random targets
num_facts = inputs.shape[0]
targets = rng.integers(0, vocab_size, size=num_facts)

print("Number of unique inputs:  ", num_facts)
print("Number of possible inputs:", vocab_size ** input_length)

print("\nSample inputs:")
for i in range(5):
    print(inputs[i])
print("Sample targets:")
for i in range(5):
    print(targets[i])

# Save to .npz file
file_name = f"len{input_length}_vocab{vocab_size}_num{num_facts}_seed{seed}"
save_dir = "datasets"
os.makedirs(save_dir, exist_ok=True)
path = f'{save_dir}/{file_name}.npz'

if os.path.exists(path): # If file exists, find a new name
    i = 1
    while os.path.exists(f'{save_dir}/{file_name}_({i}).npz'):
        i += 1
    path = f'{save_dir}/{file_name}_({i}).npz'

np.savez(path, inputs=inputs, targets=targets)
print(f"\nDataset saved to: {path}")

# %%

data = np.load(path)
print("Loaded inputs shape: ", data['inputs'].shape)
print("Loaded targets shape:", data['targets'].shape)
print()
print("Sample loaded inputs:")
for i in range(5):
    print(data['inputs'][i])
print()
print("Sample loaded targets:")
for i in range(5):
    print(data['targets'][i])

# %%
