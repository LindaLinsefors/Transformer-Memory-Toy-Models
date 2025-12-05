# %%

# Experiments with very small models
# %%

from setup import *


config = LlamaConfig(
    vocab_size = 16,
    max_position_embeddings = 3,
    hidden_size = 4,
    intermediate_size = 8,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
)

miniscule_model = LlamaForCausalLM(config)

param_count = sum(p.numel() for p in miniscule_model.parameters())
print(f"Miniscule model parameter count: {param_count}") # 300

# %%
file_path = "datasets/len3_vocab16_num2589_seed42.npz"
data = load_data(file_path, num_facts=2589)
# %%
group = "Miniscule 1"

num_facts = 50
print(f"Training with {num_facts} facts")
batches_per_epoch = 1

config.num_facts = num_facts
config.batch_size = num_facts//batches_per_epoch
trainer = Trainer(
    config,
    data=data,
    name=f"Facts_{num_facts}_Batches_{batches_per_epoch}",
    group=group,
) 
trainer.train(150)
trainer.train(3000, log_every=10)
# %%
trainer.model
'''
LlamaForCausalLM(
  (model): LlamaModel(
    (embed_tokens): Embedding(16, 4)
    (layers): ModuleList(
      (0): LlamaDecoderLayer(
        (self_attn): LlamaAttention(
          (q_proj): Linear(in_features=4, out_features=4, bias=False)
          (k_proj): Linear(in_features=4, out_features=4, bias=False)
          (v_proj): Linear(in_features=4, out_features=4, bias=False)
          (o_proj): Linear(in_features=4, out_features=4, bias=False)
        )
        (mlp): LlamaMLP(
          (gate_proj): Linear(in_features=4, out_features=8, bias=False)
          (up_proj): Linear(in_features=4, out_features=8, bias=False)
          (down_proj): Linear(in_features=8, out_features=4, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): LlamaRMSNorm((4,), eps=1e-06)
        (post_attention_layernorm): LlamaRMSNorm((4,), eps=1e-06)
      )
    )
    (norm): LlamaRMSNorm((4,), eps=1e-06)
    (rotary_emb): LlamaRotaryEmbedding()
  )
  (lm_head): Linear(in_features=4, out_features=16, bias=False)
)
'''
# %%
trainer.model.model.norm.weight
# [6.4935, 7.1187, 5.6611, 6.0845]

trainer.model.model.rotary_emb
# %%
trainer.model.model.rotary_emb



# %%

trainer.model
# %%
for param in trainer.model.parameters():
    print(param)
# %%
import matplotlib.pyplot as plt
import seaborn as sns

with torch.no_grad():
    for name, param in trainer.model.named_parameters():
        if len(param.shape) == 2:
            print(name)
            sns.heatmap(param.cpu().numpy(), cmap='bwr', cbar=True, center=0)
            plt.show()
# %%
group = "Miniscule 2"

config = LlamaConfig(
    vocab_size = 7,
    max_position_embeddings = 3,
    hidden_size = 2,
    intermediate_size = 4,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    batch_size = 343,
    num_facts = 343
)

data = load_data("datasets/len3_vocab7_num343_seed42.npz", num_facts=343)

trainer = Trainer(config, data=data, name="F_343_B_1", group=group)
print(trainer.param_count)


# %%

num_facts = 20
config.num_facts = num_facts
config.batch_size = num_facts
trainer = Trainer(config, data=data, name=f"Facts_{num_facts}_Batches_{1}", group=group,)
trainer.train(200)
# %%
trainer.train(2000, log_every=10)
# %%


# %%
group = "Miniscule 3"

config = LlamaConfig(
    vocab_size = 4,
    max_position_embeddings = 3,
    hidden_size = 2,
    intermediate_size = 4,
    num_hidden_layers = 1,
    num_attention_heads = 1,
    lr = 1e-3,
    batch_size = 343,
    num_facts = 343
)

data = load_data("datasets/len3_vocab4_num64_seed42.npz", num_facts=64)

trainer = Trainer(config, data=data, name="F_64_B_1", group=group)
print(trainer.param_count) # 62

num_facts = 20
num_batches = 1

config.num_facts = num_facts
config.batch_size = num_facts // num_batches
trainer = Trainer(config, data=data, name=f"Facts_{num_facts}_Batches_{num_batches}", group=group,)
trainer.train(200)
trainer.train(2000, log_every=10)
# %%
trainer.train(2000 * 4, log_every=10 * 5)
# %%

save_trainer(trainer)
# %%

trainer = load_trainer('models/Miniscule 3/Facts_20_Batches_5___Ep_2200.pt')
# %%

print(f"Model parameters: {trainer.param_count}")
print(f"Dataset facts:    {trainer.config.num_facts}")

from nnsight import NNsight
nn_model = NNsight(trainer.model)

with torch.no_grad():
    inputs = trainer.input_data
    with nn_model.trace(inputs) as tracer:
        after_emb = nn_model.model.layers[0].input_layernorm.input.save()
        after_att = nn_model.model.layers[0].post_attention_layernorm.input.save()
        after_mlp = nn_model.model.norm.input.save()
        after_norm = nn_model.lm_head.input.save()

from matplotlib.colors import ListedColormap
my_cmap = ListedColormap(["red", "blue", "green", "orange"])

after_emb_rand = after_emb + torch.randn_like(after_emb)*0.003


plt.figure(figsize=(9, 4))
for i, data in enumerate([after_emb_rand, after_att, after_mlp, after_norm]):
    for j in range(2):
    
        plt.subplot(2, 4, i + j*4 +1)
        if j == 0:
            c = trainer.input_data[:,-1].cpu().numpy()
        else:
            c = trainer.target_data.cpu().numpy()

        plt.scatter(data[:,-1,0].cpu().numpy(), 
                    data[:,-1,1].cpu().numpy(), 
                    c = c, 
                    cmap=my_cmap, alpha=0.5)
        
plt.tight_layout()
plt.show()
# %%
