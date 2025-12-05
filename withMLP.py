# %%
# withMLP.py

import torch
from torch import nn
from setup import *
device='cuda'

def generate_rand_to_vocab_data(config, device=device):
    inputs = torch.randn((config.num_facts, config.hidden_size), device=device)
    targets = torch.randint(0, config.vocab_size, (config.num_facts,), device=device)
    return {'inputs': inputs, 'targets': targets, 
            'data_file': None, 'num_facts': config.num_facts}


class MLPLayer(nn.Module):
    def __init__(self, config, device=device, mlp_type='relu'):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, 
                             device=device)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, 
                             device=device)
        if mlp_type == 'relu':
            self.activation = nn.ReLU()
        if mlp_type == 'gelu':
            self.activation = nn.GELU()
        
    def forward(self, input):
        x = self.fc1(input)
        x = self.activation(x)
        x = self.fc2(x)
        return input + x
    



class WithMLP(Trainer):
    def __init__(self, config, data, device=device, mlp_type='relu', **kwargs):
        super().__init__(config, data, device=device, **kwargs)

        self.model = nn.Sequential(
            MLPLayer(config, device=device, mlp_type=mlp_type),
            nn.Linear(config.hidden_size, config.vocab_size, device=device)
        )

        self.model_type = 'with_mlp'
        self.mlp_type = mlp_type
        self.optimizer = torch.optim.AdamW(self.model.parameters(), 
                                           fused=True, lr=self.config.lr)

config = LlamaConfig(
    vocab_size = 64,
    max_position_embeddings = 3,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    num_facts = 128,
    batch_size = 128,
)

data = generate_rand_to_vocab_data(config)        
trainer = WithMLP(config, data, mlp_type='relu')

# %%
import json
import os

def save_json(path: str, filename: str, data: dict):
    # Ensure the directory exists
    os.makedirs(path, exist_ok=True)
    
    # Build the full file path (ensure .json extension)
    if not filename.endswith(".json"):
        filename += ".json"
    full_path = os.path.join(path, filename)
    
    # Write the JSON file
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    
    return full_path

# %%
group = "With MLP 5"

Vs = []
Hs = []
Is = []
F_lower = []
F_upper = []

for vocab_size in [32, 48, 64, 96, 128]:
    for hidden_size in [32, 48, 64, 96, 128]:

        config = LlamaConfig(
            vocab_size = vocab_size,
            max_position_embeddings = 3,
            hidden_size = hidden_size,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 1,
            lr = 1e-3,
            num_facts = (128 + vocab_size) * hidden_size * 64,
            batch_size = (128 + vocab_size) * hidden_size * 64,
        )
        data = generate_rand_to_vocab_data(config)
        
        for intermediate_size in [32, 48, 64, 96, 128]:
            config.intermediate_size = intermediate_size

            name = f'H_{hidden_size}_V_{vocab_size}_I_{intermediate_size}'
            print(name)

            lower, upper = find_max_facts(
                WithMLP, config, data, group=group, name=name,
                search_steps=8,
                epochs=20000,
                num_facts = (intermediate_size + vocab_size) * hidden_size,
                stop_at_accuracy=0.99
            )
            
            Vs.append(vocab_size)
            Hs.append(hidden_size)
            Is.append(intermediate_size)
            F_lower.append(lower)
            F_upper.append(upper)


        save_data = {'Vs': Vs, 'Hs': Hs, 'Is': Is,
                    'F_lower': F_lower, 'F_upper': F_upper}
        save_json(path=f'saves/{group}/', 
                filename=f'max_facts_V_{vocab_size}_H_{hidden_size}', 
                data=save_data)

# %%
save_data = {'Vs': Vs, 'Hs': Hs, 'Is': Is,
                    'F_lower': F_lower, 'F_upper': F_upper}
save_json(path=f'saves/{group}/', 
        filename=f'max_facts_all_0.99_accuracy', 
        data=save_data)
# %%

# %%

import matplotlib.pyplot as plt
color_map = {32:'red', 48:'orange', 64:'green', 96:'blue', 128:'purple'}

for i in range(len(Vs)):
    x = (Vs[i]+Is[i]) * Hs[i]
    y = [F_lower[i], F_upper[i]]
    plt.plot([x, x], y, color=color_map[Is[i]])
plt.legend(title='Intermediate Size', labels=color_map.keys())
plt.grid()
plt.xlabel('Hidden Size * (Vocab Size + Intermediate Size)')
plt.ylabel('Max Facts Learned')
plt.show()


# %%


for i in range(len(Vs)):
    x = (Vs[i]+Is[i]*2) * Hs[i] + Vs[i] + Is[i] + Hs[i]
    y = [F_lower[i], F_upper[i]]
    plt.plot([x, x], y, color=color_map[Is[i]])
    
plt.legend(title='Vocab Size', labels=color_map.keys())
plt.grid()
plt.xlabel(f'Parameter count (including biases)')
plt.ylabel('Max Facts Learned')
plt.show()
# %%

factor = 4

for i in range(len(Vs)):
    x = (Vs[i]+Is[i]*factor) * Hs[i]
    y = [F_lower[i], F_upper[i]]
    plt.plot([x, x], y, color=color_map[Is[i]])
    
plt.legend(title='Vocab Size', labels=color_map.keys())
plt.grid()
plt.xlabel(f'Hidden Size * (Vocab Size + Intermediate Size*{factor})')
plt.ylabel('Max Facts Learned')
plt.show()
# %%
color_map = {32:'red', 48:'orange', 64:'yellow', 96:'green', 128:'blue'}
# %%


import statsmodels.api as sm
import numpy as np


X = np.array([(Vs[i]+Is[i]*factor) * Hs[i] for i in range(len(Vs))]*2)
Y = np.array(F_lower + F_upper)
    # adds intercept term
model = sm.OLS(Y, X).fit()
print(model.summary())
# %%

for i in range(len(Vs)):
    x = (Vs[i]+Is[i]*factor) * Hs[i]
    y = [F_lower[i], F_upper[i]]
    plt.plot([x, x], y, color=color_map[Is[i]])

X_line = np.linspace(X.min(), X.max(), 100)
Y_pred = model.predict(X_line)
plt.plot(X_line, Y_pred, 'k--', lw=1)
    
plt.legend(title='Vocab Size', labels=color_map.keys())
plt.grid()
plt.xlabel(f'Hidden Size * (Vocab Size + Intermediate Size*{factor})')
plt.ylabel('Max Facts Learned')
plt.show()
# %%

group = "With MLP 6"

config = LlamaConfig(
    vocab_size = 32,
    max_position_embeddings = 3,
    hidden_size = 32,
    intermediate_size = 32*4,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    num_facts = 1000,
    batch_size = 1000,
        )

trainer = WithMLP(config, data=generate_rand_to_vocab_data(config), 
                  name=f"H_{config.hidden_size}_V_{config.vocab_size}_I_{config.intermediate_size}_F_{config.num_facts}", group=group)

trainer.train(10000, log_every=100)

save_trainer(trainer)
# %%


sort_mask = torch.argsort(trainer.target_data)
targets = trainer.target_data[sort_mask]
inputs = trainer.input_data[sort_mask]

with torch.no_grad():
    pre_act = trainer.model[0].fc1(trainer.input_data)
act_relu = pre_act > 0.0 

#  %%
plt.figure(figsize=(10, 30))
plt.imshow(act_relu.cpu().numpy(), cmap='bwr', aspect='auto')
plt.colorbar()
plt.show()
# %%
