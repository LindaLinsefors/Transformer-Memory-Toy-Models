# %%
from setup import *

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
trainer.train(3)

data = load_data('datasets/len3_vocab256_num3711200_seed42.npz', 256)
trainer = Trainer(config, data=data)    
trainer.train(3)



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
