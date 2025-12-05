# %%
project_name = "Transformer Memory Toy Models"

import json
import os
from sympy import fu
import wandb
import numpy as np
import torch
from transformers import (LlamaConfig, LlamaForCausalLM)
import copy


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
        self.model_type = 'llama'

        self.config = copy.deepcopy(config)
        self.config.batch_size = min(self.config.batch_size, self.config.num_facts)

        self.model = LlamaForCausalLM(self.config).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), 
                                           fused=True, lr=self.config.lr)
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

                    outputs = self.model(inputs)
                    if self.model_type == 'llama':
                        logits = outputs.logits[:,-1]
                    else:
                        logits = outputs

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



def save_trainer(trainer):
    file_name = trainer.run_name if trainer.run_name is not None else "no_name"
    file_name += f"___Ep_{trainer.epoch}"
    save_dir = f"models/{trainer.group}"
    os.makedirs(save_dir, exist_ok=True)
    path = f'{save_dir}/{file_name}.pt'

    if os.path.exists(path): # If file exists, find a new name
        i = 1
        while os.path.exists(f'{save_dir}/{file_name}_({i}).pt'):
            i += 1
        path = f'{save_dir}/{file_name}_({i}).pt'

    torch.save(trainer, path)
    print(f"Trainer saved to: {path}")
    

def load_trainer(path, device='cuda'):
    trainer = torch.load(path, weights_only=False)
    trainer.device = device
    trainer.model.to(device)
    trainer.input_data = trainer.input_data.to(device)
    trainer.target_data = trainer.target_data.to(device)
    return trainer


def find_max_facts(TrainerClass, config, data, group="Test", name='', search_steps = 8,
                   lower_bound=0, upper_bound=None, num_facts=None,
                   batches_per_epoch=1, epochs=5000, stop_at_accuracy=1):
    
    def test_num_facts(n, data):
        config.num_facts = n
        config.batch_size = n // batches_per_epoch

        data = data.copy()
        data['inputs' ] = data['inputs' ][: config.num_facts]
        data['targets'] = data['targets'][: config.num_facts]
        data['num_facts'] = config.num_facts

        trainer = TrainerClass(
            config,
            data=data,
            name=name + f'_F_{n}',
            group=group,
        )
        learned_all = trainer.train(100, log_every=10, stop_at_accuracy=stop_at_accuracy)
        if not learned_all:
            learned_all = trainer.train(epochs-100, log_every=100, stop_at_accuracy=stop_at_accuracy)
        
        return learned_all
    
    if num_facts is None:
        num_facts = lower_bound + upper_bound // 2 if upper_bound is not None else lower_bound * 2
    if num_facts <= 0:
        raise ValueError(f"Invalid number of facts to test: {num_facts}")
    
    for _ in range(search_steps):
        learned_all = test_num_facts(num_facts, data)

        if learned_all:
            lower_bound = num_facts
        else:
            upper_bound = num_facts

        if upper_bound is None:
            num_facts = lower_bound * 2 
        else:
            num_facts = (lower_bound + upper_bound) // 2
        
        print(f"Bounds: {lower_bound} to {upper_bound}")

    return lower_bound, upper_bound


def save_json(path: str, filename: str, data: dict):
    # Ensure the directory exists
    os.makedirs(path, exist_ok=True)
    
    full_path = os.path.join(path, filename)

    if os.path.exists(f'{full_path}.json'): # If file exists, find a new name
        i = 1
        while os.path.exists(f'{full_path}_({i}).json'):
            i += 1
        full_path = f'{full_path}_({i}).json'
    else:
        full_path = f'{full_path}.json'

    
    # Write the JSON file
    with open(full_path, "w") as f:
        json.dump(data, f, indent=4)
    
    return full_path

            
# %%
