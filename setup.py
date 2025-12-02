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
        self.optimizer = torch.optim.AdamW(self.model.parameters(), 
                                           fused=True, lr=config.lr)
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

    
    def train(self, epochs, log_every=1, stop_at_accuracy=None):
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

                    if stop_at_accuracy is not None and epoch_accuracy >= stop_at_accuracy:
                        #print(f"Reached full accuracy at epoch {self.epoch}. Stopping training.")
                        return True
        if stop_at_accuracy is not None:
            return False
# %%
