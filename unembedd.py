# %%
from torch import nn
from setup import *

def generate_rand_to_vocab_data(config, device='cuda'):
    inputs = torch.randn((config.num_facts, config.hidden_size), device=device)
    targets = torch.randint(0, config.vocab_size, (config.num_facts,), device=device)
    return {'inputs': inputs, 'targets': targets, 
            'data_file': None, 'num_facts': config.num_facts}


class UnembeddOnly(Trainer):
    def __init__(self, config, data, device='cuda', **kwargs):
        super().__init__(config, data, device=device, **kwargs)
        self.model = nn.Linear(config.hidden_size, config.vocab_size, 
                               device=device)
        self.model_type = 'unembedd_only'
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
trainer = UnembeddOnly(config, data)

# %%
group = "Unembedd Only 1"
trainer = UnembeddOnly(config, data, group=group, name="F_128_B_1")
trainer.train(3000, log_every=10, stop_at_accuracy=1)

# %%
trainer.train(1000, log_every=10)
# %%
group = "Unembedd Only 1"
config = LlamaConfig(
    vocab_size = 64,
    max_position_embeddings = 3,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    num_facts = 4096,
    batch_size = 128,
)
data = generate_rand_to_vocab_data(config)

find_max_facts(UnembeddOnly, config, data, group=group, 
               search_steps=6, 
               epochs=10000,
               lower_bound=128)
# %%



group = "Unembedd Only 2"
config = LlamaConfig(
    vocab_size = 128,
    max_position_embeddings = 3,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    num_facts = 4096,
    batch_size = 128,
)
data = generate_rand_to_vocab_data(config)

find_max_facts(UnembeddOnly, config, data, group=group, 
               search_steps=6, 
               epochs=20000,
               lower_bound=128)

# %%
group = "Unembedd Only 3"

Vs = []
Hs = []
Fs = []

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
            num_facts = 8192,
            batch_size = 128,
        )
        data = generate_rand_to_vocab_data(config)

        max_facts = find_max_facts(
            UnembeddOnly, config, data, group=group,
            search_steps=8,
            epochs=20000,
            lower_bound=(vocab_size + hidden_size)//2
        )
        
        Vs.append(vocab_size)
        Hs.append(hidden_size)
        Fs.append(max_facts)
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

save_data = {'Vs': Vs, 'Hs': Hs, 'Fs': Fs}
save_json(path=f'saves/{group}/', 
          filename='max_facts', 
          data=save_data)
# %%

Vs = torch.tensor(Vs)
Hs = torch.tensor(Hs)
Fs = torch.tensor(Fs)

parameters = Vs * Hs

# %%
import matplotlib.pyplot as plt
plt.scatter(parameters.numpy(), Fs.numpy(), c=Hs.numpy(), cmap='viridis')
plt.xlabel("Number of Parameters (Vocab Size x Hidden Size)")
plt.ylabel("Max Facts")
plt.title("Unembedd Only Model: Max Facts vs Number of Parameters")
plt.grid(True)
plt.colorbar(label='Hidden Size')
plt.show()




# %%

print("Vs:", Vs)
print("Hs:", Hs)
print("Fs:", Fs)
# %%
Vs[11], Hs[11], Fs[11]
# %%
group = "Unembedd Only 4"
config = LlamaConfig(
    vocab_size = Vs[11].item(),
    max_position_embeddings = 3,
    hidden_size = Hs[11].item(),
    intermediate_size = 64,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    num_facts = Fs[11].item(),
    batch_size = Fs[11].item(),
)

data = generate_rand_to_vocab_data(config)
name = f"V_{config.vocab_size}_H_{config.hidden_size}_F_{config.num_facts}"
trainer = UnembeddOnly(config, data, group=group, name=name)

trainer.train(20000, log_every=100, )

# %%
save_trainer(trainer)
# Trainer saved to: models/Unembedd Only 4/V_64_H_48_F_672___Ep_20000.pt
# %%

inputs = data['inputs'].clone()
targets = data['targets'].clone()
# %%
input_norms = inputs.norm(dim=1)

plt.hist(input_norms.cpu().numpy())
plt.title("Histogram of Input Vector Norms")
plt.xlabel("Norm")
plt.ylabel("Frequency")
plt.show()

# %%

inputs_for_target = []
target_vectors = []

for target in range(config.vocab_size):
    target_vector = torch.zeros((config.hidden_size,), device=inputs.device)

    mask = (targets == target)
    selected_inputs = inputs[mask]
    inputs_for_target.append(selected_inputs)

    target_vector = (selected_inputs/(input_norms[mask]**2)[:, None]).mean(dim=0)
    #target_vector = (selected_inputs).mean(dim=0)

    target_vectors.append(target_vector)


sims = []
for i in range(config.vocab_size):

    v1 = trainer.model.weight.data[i]
    v2 = target_vectors[i]
    sim = (v1*v2).sum() / (v1.norm() * v2.norm())

    sims.append(sim.item())

plt.hist(sims, bins=30)
plt.show()
    

# %%
config
# %%


deepcopy_trainer = load_trainer('models/Unembedd Only 4/V_64_H_48_F_672___Ep_20000.pt')
for i in range(config.vocab_size):
    weights = deepcopy_trainer.model.weight.data[i]
    #deepcopy_trainer.model.weight.data[i] = target_vectors[i] * weights.norm() / target_vectors[i].norm()
    deepcopy_trainer.model.weight.data[i] = weights * 2

with torch.no_grad():
    logits = deepcopy_trainer.model(inputs)
loss = deepcopy_trainer.loss_fn(logits, targets)
print('loss: ', loss.item())
accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()
print('accuracy: ', accuracy)

trainer = load_trainer('models/Unembedd Only 4/V_64_H_48_F_672___Ep_20000.pt')
with torch.no_grad():
    logits = trainer.model(inputs)
loss = trainer.loss_fn(logits, targets)
print('loss: ', loss.item())
accuracy = (logits.argmax(dim=-1) == targets).float().mean().item()
print('accuracy: ', accuracy)
# %%
