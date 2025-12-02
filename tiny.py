# Experiments with very small models
# %%
from setup import *


config = LlamaConfig(
    vocab_size = 64,
    max_position_embeddings = 3,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
)

tiny_model = LlamaForCausalLM(config)

param_count = sum(p.numel() for p in tiny_model.parameters())
print(f"Tiny model parameter count: {param_count}") # 4656

file_path = "datasets/len3_vocab64_num165785_seed42.npz"
data = load_data(file_path, num_facts=32768)

# %%
group = "Tiny 1"
batches_per_epoch = 8

for num_facts in [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
    config.num_facts = num_facts
    config.batch_size = num_facts//batches_per_epoch

    trainer = Trainer(
        config,
        data=data,
        name=f"Facts_{num_facts}_Batches_{batches_per_epoch}",
        group=group,
    )
    trainer.train(
        epochs=500,
        stop_at_full_accuracy=True
    )


# %%
group = "Tiny 2"
batches_per_epoch = 8
num_facts = 1024

for batches_per_epoch in [1, 2, 4, 8, 16, 32, 64]:
    config.num_facts = num_facts
    config.batch_size = num_facts//batches_per_epoch

    trainer = Trainer(
        config,
        data=data,
        name=f"Facts_{num_facts}_Batches_{batches_per_epoch}",
        group=group,
    )
    trainer.train(
        epochs=500,
        stop_at_full_accuracy=False
    )
# %%
group = "Tiny 3"
num_facts = 2048
for batches_per_epoch in [1, 2, 4]:
    config.num_facts = num_facts
    config.batch_size = num_facts//batches_per_epoch

    trainer = Trainer(
        config,
        data=data,
        name=f"Facts_{num_facts}_Batches_{batches_per_epoch}",
        group=group,
    )
    trainer.train(
        epochs=500 * 16//batches_per_epoch,
        stop_at_full_accuracy=False
    )
# %%

group = "Tiny 4"
batches_per_epoch = 4

config.num_facts = 2048
config.batch_size = config.num_facts//batches_per_epoch
config.lr = 1e-3

trainer = Trainer(config=config, data=data, name="LR_1e-3_B_4", group=group)
trainer.train(20, log_every=1)
trainer.train(980, log_every=20)  # Continue training to 1000 epochs
trainer.train(4000, log_every=100)  # Continue training to 5000 epochs
trainer.train(35000, log_every=100)  # Continue training to 30000 epochs
trainer.train(35000, log_every=100)  # Continue training to 30000 epochs
# %%
group = "Tiny 5" 
batches_per_epoch = 2
data_2048 = load_data(file_path, num_facts=2048)

# Parameter count: 4656
config.num_facts = 2000

config.batch_size = config.num_facts//batches_per_epoch
data = data_2048.copy()
data['inputs' ] = data['inputs' ][: config.num_facts]
data['targets'] = data['targets'][: config.num_facts]

trainer = Trainer(config=config, data=data, name=f'F_{config.num_facts}_B{batches_per_epoch}', group=group)
trainer.train(100, log_every=1, stop_at_full_accuracy=True)
trainer.train(5000, log_every=10, stop_at_full_accuracy=True)


# %%
trainer.train(5000, log_every=10, stop_at_full_accuracy=True)
# %%
def test_num_facts(n, config, data, batches_per_epoch=2, group="Tiny 5"):
    config.num_facts = n
    config.batch_size = n // batches_per_epoch

    data = data.copy()
    data['inputs' ] = data['inputs' ][: config.num_facts]
    data['targets'] = data['targets'][: config.num_facts]

    trainer = Trainer(
        config,
        data=data,
        name=f"F_{n}_B_{batches_per_epoch}",
        group=group,
    )
    learned_all = trainer.train(100, log_every=1, stop_at_accuracy=1)
    if not learned_all:
        learned_all = trainer.train(10000, log_every=10, stop_at_accuracy=1)
    
    return learned_all

batches_per_epoch = 1
print(f"Testing with {batches_per_epoch} batches per epoch")

lower_bound = 1024
upper_bound = 2048
num_facts = num_facts = (lower_bound + upper_bound) // 2
data = load_data(file_path, num_facts=8192)

learned_all = True

for _ in range(4):
    learned_all = test_num_facts(
        num_facts, config, data, 
        batches_per_epoch=batches_per_epoch)

    if learned_all:
        lower_bound = num_facts
    else:
        upper_bound = num_facts

    if upper_bound is None:
        num_facts = lower_bound * 2 
    else:
        num_facts = (lower_bound + upper_bound) // 2
    
    print(f"Bounds: {lower_bound} to {upper_bound}")

# %%
def test_num_facts(n, config, data, batches_per_epoch=2, group="Tiny 6", 
                   stop_at_accuracy=0.99, epochs=5000):
    config.num_facts = n
    config.batch_size = n // batches_per_epoch

    data = data.copy()
    data['inputs' ] = data['inputs' ][: config.num_facts]
    data['targets'] = data['targets'][: config.num_facts]

    trainer = Trainer(
        config,
        data=data,
        name=f"F_{n}_B_{batches_per_epoch}",
        group=group,
    )
    learned_all = trainer.train(100, log_every=1, stop_at_accuracy=stop_at_accuracy)
    if not learned_all:
        learned_all = trainer.train(epochs-100, log_every=10, stop_at_accuracy=stop_at_accuracy)
    
    return learned_all

# %%
batches_per_epoch = 2
epochs = 5000
print(f"Testing with {epochs} epochs and {batches_per_epoch} batches per epoch")

lower_bound = 1024
upper_bound = 2048
num_facts = num_facts = (lower_bound + upper_bound) // 2
data = load_data(file_path, num_facts=8192)

learned_all = True

for _ in range(8):
    learned_all = test_num_facts(
        num_facts, config, data, 
        batches_per_epoch=batches_per_epoch)

    if learned_all:
        lower_bound = num_facts
    else:
        upper_bound = num_facts

    if upper_bound is None:
        num_facts = lower_bound * 2 
    else:
        num_facts = (lower_bound + upper_bound) // 2
    
    print(f"Bounds: {lower_bound} to {upper_bound}")
# %%
