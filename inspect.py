# %%
import inspect
from trl import SFTTrainer

# %%
print(inspect.getsource(SFTTrainer))
# %%

from transformers import LlamaForCausalLM
print(inspect.getsource(LlamaForCausalLM))


# %%

from transformers import LlamaForSequenceClassification
print(inspect.getsource(LlamaForSequenceClassification))
# %%

from transformers.models.llama.modeling_llama import GenericForSequenceClassification
print(inspect.getsource(GenericForSequenceClassification))
# %%
