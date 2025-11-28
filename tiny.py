# Experiments with very small models
# %%
from setup import *

# %%

config = LlamaConfig(
    vocab_size = 64,
    max_position_embeddings = 3,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 1,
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
batches_per_epoch = 8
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
