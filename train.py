# %%
project_name = "Transformer Memory Toy Models"


import wandb
import numpy as np
import torch
from transformers import (LlamaConfig, LlamaForCausalLM)


wandb.login() # Login to wandb

def load_data(file_path, num_facts, device='cpu'):
    data = np.load(file_path)
    return {"inputs": torch.tensor(data['inputs'][:num_facts], device=device), 
            "targets": torch.tensor(data['targets'][:num_facts], device=device),
            "data_file": file_path,
            "num_facts": num_facts}

class Trainer:
    def __init__(self, config, data=None,
                 group="Test", name=None, device='cuda'):
        self.device = device

        self.config = config
        self.config.batch_size = min(self.config.batch_size, self.config.num_facts)

        self.model = LlamaForCausalLM(config).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), fused=True)
        self.param_count = sum(p.numel() for p in self.model.parameters())
        self.run_id = None
        self.run_name = name
        self.group = group
        self.batches_per_epoch = self.config.num_facts // self.config.batch_size

        if self.config.num_facts % self.config.batch_size != 0:
            self.batches_per_epoch += 1

        if data is None:
            data = load_data(self.config.data_file, self.config.num_facts, device=device)
            self.config.data_file = data['data_file']
            self.config.num_facts = min(self.config.num_facts, data['num_facts'])
        
        self.input_data  = data['inputs' ][:self.config.num_facts].to(device)
        self.target_data = data['targets'][:self.config.num_facts].to(device)
        
        self.epoch = 0
        self.step = 0
        self.log = []

        self.loss_fn = torch.nn.CrossEntropyLoss()
        
    def create_wandb_run(self):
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

    
    def train(self, epochs, log_every=1):
        if self.run_id is None:
            self.create_wandb_run()
        
        with wandb.init(project=project_name, id=self.run_id, resume="must",
                        settings=wandb.Settings(silent=True)):
            
            for _ in range(epochs):
                self.epoch += 1
                epoch_loss = 0.0
                epoch_accuracy = 0.0

                data_idx = torch.randperm(self.config.num_facts, device=self.device)
                
                for batch in range(self.batches_per_epoch):
                    self.step += 1
                    self.optimizer.zero_grad()

                    batch_idx = data_idx[batch*self.config.batch_size:(batch+1)*self.config.batch_size]
                    inputs = self.input_data[batch_idx]
                    targets = self.target_data[batch_idx]

                    outputs = self.model(
                        inputs, 
                        attention_mask=torch.ones_like(inputs))
                    logits = outputs.logits[:,-1]

                    loss = self.loss_fn(logits, targets)
                    loss.backward()
                    self.optimizer.step()

                    if self.epoch % log_every == 0:
                        epoch_loss += loss.item()
                        preds = torch.argmax(logits, dim=-1)
                        accuracy = (preds == targets).float().mean().item()
                        epoch_accuracy += accuracy

                if self.epoch % log_every == 0:
                    epoch_loss /= self.batches_per_epoch
                    epoch_accuracy /= self.batches_per_epoch

                    log_item = {
                        "epoch": self.epoch,
                        "step": self.step,
                        "loss": epoch_loss,
                        "accuracy": epoch_accuracy
                    }

                    self.log.append(log_item)
                    wandb.log(log_item)

# %% 
# Train a small model for testing

config = LlamaConfig(
    vocab_size = 256,
    max_position_embeddings = 3,
    hidden_size = 128,
    intermediate_size = 256,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    batch_size = 128, #Recommended batch size: 4096–16384
    data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
    num_facts = 256,
)

trainer = Trainer(config)    
trainer.train(10)

data = load_data('datasets/len3_vocab256_num3711200_seed42.npz', 256)
trainer = Trainer(config, data=data)    
trainer.train(10)



# %% Run experiments with different number of facts

group = "Experiment 1"
for num_facts in [128]: #256, 512, 1024, 2048, 4096, 8192]:

    config = LlamaConfig(
        vocab_size = 256,
        max_position_embeddings = 3,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        batch_size = 8192, #Recommended batch size: 4096–16384
        data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
        num_facts = num_facts,
    )

    trainer = Trainer(config, name=f"Facts_{num_facts}", group=group)
    trainer.train(5000)
# %%
group = "Experiment 2"
for num_facts in [128, 256, 512, 1024, 2048, 4096, 8192]:

    config = LlamaConfig(
        vocab_size = 256,
        max_position_embeddings = 3,
        hidden_size = 128,
        intermediate_size = 256,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        batch_size = 8192, #Recommended batch size: 4096–16384
        data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
        num_facts = num_facts,
    )

    trainer = Trainer(config, name=f"Facts_{num_facts}", group=group)
    trainer.train(20, log_every=1)
    trainer.train(980, log_every=20)  # Continue training to 1000 epochs
    trainer.train(4000, log_every=100)  # Continue training to 5000 epochs
    trainer.train(5000, log_every=500)  # Continue training to 10000 epochs


# %%
group = "Experiment 4"

# Try smaller models and smaller batch sizes

#for num_facts in [128, 256, 512, 1024, 2048]:
#for num_facts in [512, 1024, 2048]:
for num_facts in [4096, 8192, 16384, 32768]:
    config = LlamaConfig(
        vocab_size = 256,
        max_position_embeddings = 3,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        batch_size = num_facts//32, #Recommended batch size: 4096–16384
        data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
        num_facts = num_facts,
    )

    if num_facts == 128:
        print(trainer.param_count)

    trainer = Trainer(config, name=f"Facts_{num_facts}", group=group)
    trainer.alt_train(50, log_every=1)
    #trainer.alt_train(480, log_every=20)  # Continue training to 500 epochs
    #trainer.alt_train(4000, log_every=100)  # Continue training to 5000 epochs

# %%
trainer.alt_train(150, log_every=10)
# %%

group = "Experiment 5"
num_facts = 32768
for batch_size in [1024, 2048, 4096, 8192, 16384, 32768]:

    config = LlamaConfig(
        vocab_size = 256,
        max_position_embeddings = 3,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        batch_size = batch_size, 
        data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
        num_facts = num_facts,
    )

    name = f"Facts_{num_facts}_Batch_{batch_size}"
    trainer = Trainer(config, name=name, group=group)
    trainer.alt_train(50, log_every=1)
    trainer.alt_train(150, log_every=10)  # Continue training to 200 epochs
    trainer.alt_train(150, log_every=10)  # Continue training to 350 epochs
# %%

group = "Experiment 6"
num_facts = 32768
for batch_size in [1024, 2048, 4096, 8192, 16384, 32768]:

    config = LlamaConfig(
        vocab_size = 256,
        max_position_embeddings = 3,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        batch_size = batch_size, 
        data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
        num_facts = num_facts,
    )

    name = f"Facts_{num_facts}_Batch_{batch_size}"
    trainer = Trainer(config, name=name, group=group)
    trainer.train(50, log_every=1)
    trainer.train(150, log_every=10)  # Continue training to 200 epochs
    trainer.train(150, log_every=10)  # Continue training to 350 epochs
# %%
group = "cpu vs cuda test"
# result: cuda is faster for this size of model and batch size

num_facts = 32768
batch_size = 2048

config = LlamaConfig(
    vocab_size = 256,
    max_position_embeddings = 3,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    batch_size = batch_size, 
    data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
    num_facts = num_facts,
)

for device in ['cpu', 'cuda']:
    name = f"device_{device}"
    trainer = Trainer(config, device=device, name=name, group=group)
    trainer.train(50, log_every=1)
    trainer.train(150, log_every=10)  # Continue training to 200 epochs
    trainer.train(150, log_every=10)  # Continue training to 350 epochs

# %%
# %%
group = "Test 1"

num_facts = 32768
batch_size = 2048
device = 'cuda'

config = LlamaConfig(
    vocab_size = 256,
    max_position_embeddings = 3,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    batch_size = batch_size, 
    data_file = 'datasets/len3_vocab256_num3711200_seed42.npz',
    num_facts = num_facts,
)

name = "normal"
trainer = Trainer(config, device=device, name=name, group=group)
trainer.train(50, log_every=1)
trainer.train(150, log_every=10)  # Continue training to 200 epochs

name = "preloaded_data"
data = load_data(config.data_file, config.num_facts)
trainer = Trainer(config, data=data, device=device, name=name, group=group)
trainer.train(50, log_every=1)
trainer.train(150, log_every=10)  # Continue training to 200 epochs

# %%
