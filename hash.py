# Generate data using hash functions.

# This has the drawback that I can't varry the number of facts 
# independently of the input length and vocab size.

# I have therefore abandoned this approach in favor of generating random data.

# %%

project_name = "Transformer Memory Toy Models"
group = "Hash"

import wandb
import torch
from transformers import (LlamaForSequenceClassification, 
                          LlamaConfig,
                          LlamaForCausalLM)

torch.set_default_device("cuda")


input_length = 2 # or 3
batch_size = 32
vocab_size = 100
num_batches = 5


def hash3(x): # Code by ChatGPT
    """
    x: int32 or int64 tensor of shape [B, 3]
    returns: int32 tensor of shape [B]
    """
    x = x.to(torch.int32)
    h  = x[:,0] * 0x85EBCA6B
    h ^= x[:,1] * 0xC2B2AE35
    h ^= x[:,2] * 0x27D4EB2F
    h ^= (h >> 16); h *= 0x7FEB352D
    h ^= (h >> 15); h *= 0x846CA68B
    h ^= (h >> 16)
    return h

def hash2(x): # Code by ChatGPT
    """
    x: int32 or int64 tensor of shape [B, 2]
    returns: int32 tensor of shape [B]
    """
    x = x.to(torch.int32)
    h  = x[:,0] * 0x85EBCA6B
    h ^= x[:,1] * 0xC2B2AE35
    h ^= (h >> 16); h *= 0x7FEB352D
    h ^= (h >> 15); h *= 0x846CA68B
    h ^= (h >> 16)
    return h

def generate_data(batch_size, input_length, vocab_size):
    inputs = torch.randint(
        0, vocab_size, (batch_size, input_length), dtype=torch.long)

    if input_length == 2:
        targets = hash2(inputs)
    elif input_length == 3:
        targets = hash3(inputs) 
    else:
        raise ValueError("Unsupported input length")
    
    targets = (targets % vocab_size).long()
    return inputs, targets
    

config = LlamaConfig(
    vocab_size = 256,
    max_position_embeddings = 2,
    hidden_size = 128,
    intermediate_size = 256,
    num_hidden_layers = 4,
    num_attention_heads = 4,
    batch_size = 32,
)


class Trainer:
    def __init__(self, config, group=group, name=None):
        self.config = config
        self.model = LlamaForCausalLM(config).to("cuda")
        self.optimizer = torch.optim.AdamW(self.model.parameters())
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.run_id = None
        self.run_name = name
        self.group = group

    def train(self, steps):
        if self.run_id is None:
            if self.run_name is None:
                with wandb.init(project=project_name, 
                                group=self.group,
                                config = vars(self.config),
                                settings = wandb.Settings(silent=True)
                                ) as run:
                    self.run_id = run.id
                    self.run_name = run.name
            
            else:
                with wandb.init(project=project_name, 
                                group=self.group,
                                name=self.run_name,
                                config = vars(self.config),
                                settings = wandb.Settings(silent=True)
                                ) as run:
                    self.run_id = run.id

        with wandb.init(project=project_name, id=self.run_id, resume="must",
                        settings=wandb.Settings(silent=True)):
            
            for _ in range(steps):
                inputs, targets = generate_data(
                    batch_size = self.config.batch_size, 
                    input_length = self.config.max_position_embeddings, 
                    vocab_size = self.config.vocab_size)
                targets = torch.stack([torch.ones_like(targets)*-100, targets], dim=1)

                outputs = self.model(input_ids=inputs, 
                                attention_mask=torch.ones_like(inputs),
                                labels=targets)
                loss = outputs.loss
                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

trainer = Trainer(config)
trainer.train(10)
# %%


model = LlamaForCausalLM(config)
model.to("cuda")

optimizer = torch.optim.AdamW(model.parameters())
num_batches = 10

for _ in range(num_batches):
    inputs, targets = generate_data(batch_size, input_length, vocab_size)
    targets = torch.stack([torch.ones_like(targets)*-100, targets], dim=1)

    outputs = model(input_ids=inputs, 
                    attention_mask=torch.ones_like(inputs),
                    labels=targets)
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()


# %%

config = LlamaConfig(
    vocab_size = 256, #
    max_position_embeddings = 2,
    hidden_size = 128,
    intermediate_size = 256,
    num_hidden_layers = 4,
    num_attention_heads = 4, # Number of attention heads per block. hidden_size must be divisible by this.
    batch_size = 32,
)

model = LlamaForCausalLM(config)
print(config.num_attention_heads)
print(sum(p.numel() for p in model.parameters()))
print(model)
# %%
