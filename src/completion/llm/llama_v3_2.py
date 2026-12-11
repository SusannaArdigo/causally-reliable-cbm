import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from src.completion.llm.llm_client import llm_client


def get_pretrained_llm(cfg):
    """Load using the saved Hugging Face login (or HF_TOKEN), without logging in again."""
    model_kwargs = dict(cfg.get('llm_model_kwargs', {}))
    device_map = model_kwargs.get('device_map', 'auto')
    if device_map == 'auto':
        device_map = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu'
        )
    model_kwargs['device_map'] = device_map

    dtype = model_kwargs.pop('torch_dtype', model_kwargs.pop('dtype', 'auto'))
    if dtype == 'auto':
        dtype = torch.float32 if device_map == 'cpu' else torch.float16
    elif isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    model_kwargs['dtype'] = dtype

    if cfg.get('load_in_fourbit', False):
        if not torch.cuda.is_available():
            raise ValueError('This loader requires CUDA for bitsandbytes 4-bit loading.')
        fourbit = cfg.get('fourbit_kwargs', {})
        model_kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=fourbit.get('double_quant', True),
            bnb_4bit_quant_type=fourbit.get('quant_type', 'nf4'),
            bnb_4bit_compute_dtype=dtype,
        )

    # Check tokenizer access before downloading the much larger model weights.
    tokenizer = AutoTokenizer.from_pretrained(cfg.llm_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.llm_name, **model_kwargs)
    model.eval()
    return model, tokenizer


class LlamaClient(llm_client):
    """Local chat generation with the same interface as the hosted LLM clients."""

    def __init__(self, cfg):
        self.temperature = cfg.get('temperature', 0)
        self.max_tries = cfg.get('max_tries', 1)
        if self.max_tries < 1:
            raise ValueError('llm.max_tries must be at least 1.')
        self.generation_kwargs = dict(cfg.get('generation_kwargs', {}))
        self.generation_kwargs.setdefault('max_new_tokens', 256)
        self.model, self.tokenizer = get_pretrained_llm(cfg)

    def invoke(self, question, temperature=None):
        temperature = self.temperature if temperature is None else temperature
        messages = [
            {'role': 'system', 'content': 'You are a helpful AI assistant.'},
            {'role': 'user', 'content': question},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors='pt', return_dict=True,
        ).to(self.model.device)
        kwargs = dict(self.generation_kwargs)
        kwargs['do_sample'] = temperature > 0
        if temperature > 0:
            kwargs['temperature'] = temperature
        else:
            kwargs.pop('temperature', None)
        kwargs.setdefault('pad_token_id', self.tokenizer.eos_token_id)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        # Only parse generated text; the prompt itself contains example answer tags.
        answer_ids = output[0, inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
