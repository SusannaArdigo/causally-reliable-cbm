import unittest
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

from src.completion.llm.llama_v3_2 import LlamaClient, get_pretrained_llm
from src.completion.completion_block import complete_graph_with_llm


MODULE = 'src.completion.llm.llama_v3_2'


class LlamaClientTests(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.load('conf/llm/llama.yaml')

    def test_cpu_loader_uses_saved_auth_and_separates_generation_settings(self):
        with patch(f'{MODULE}.AutoTokenizer.from_pretrained') as tokenizer, \
             patch(f'{MODULE}.AutoModelForCausalLM.from_pretrained') as model, \
             patch(f'{MODULE}.torch.cuda.is_available', return_value=False), \
             patch(f'{MODULE}.torch.backends.mps.is_available', return_value=False):
            get_pretrained_llm(self.cfg)
        tokenizer.assert_called_once_with(self.cfg.llm_name)
        model.assert_called_once_with(
            self.cfg.llm_name, device_map='cpu', dtype=torch.float32,
        )
        model.return_value.eval.assert_called_once()

    def test_generation_decodes_only_the_answer_and_supports_causal_voting(self):
        model = Mock(device=torch.device('cpu'))
        model.generate.return_value = torch.tensor([[1, 2, 3, 7, 8]])
        tokenizer = Mock(eos_token_id=0)
        tokenizer.apply_chat_template.return_value = BatchEncoding({
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones((1, 3), dtype=torch.long),
        })
        tokenizer.decode.return_value = '<answer>B</answer>'
        with patch(f'{MODULE}.get_pretrained_llm', return_value=(model, tokenizer)):
            client = LlamaClient(self.cfg)
        self.assertEqual(client.invoke_with_retry('Example: <answer>A</answer>'), 'B')
        self.assertEqual(tokenizer.decode.call_args.args[0].tolist(), [7, 8])
        self.assertFalse(model.generate.call_args.kwargs['do_sample'])
        self.assertNotIn('temperature', model.generate.call_args.kwargs)
        client.invoke('A query', temperature=0.3)
        self.assertTrue(model.generate.call_args.kwargs['do_sample'])
        self.assertEqual(model.generate.call_args.kwargs['temperature'], 0.3)

    def test_real_transformers_generation_with_tiny_offline_llama(self):
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            bos_token_id=1, eos_token_id=None, pad_token_id=0,
        )).eval()
        tokenizer = Mock(eos_token_id=0)
        tokenizer.apply_chat_template.return_value = BatchEncoding({
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.ones((1, 3), dtype=torch.long),
        })
        tokenizer.decode.return_value = 'generated text'
        self.cfg.generation_kwargs.max_new_tokens = 2
        with patch(f'{MODULE}.get_pretrained_llm', return_value=(model, tokenizer)):
            client = LlamaClient(self.cfg)
        self.assertEqual(client.invoke('A query'), 'generated text')
        self.assertEqual(tokenizer.decode.call_args.args[0].numel(), 2)

    def test_completion_uses_local_client_for_both_rag_and_causal_queries(self):
        cfg = OmegaConf.create({
            'llm': self.cfg, 'rag': {'query_strategy': 'expansion'},
            'dataset': {}, 'completion': {},
        })
        module = 'src.completion.completion_block'
        with patch(f'{module}.LlamaClient') as client, \
             patch(f'{module}.llm_client') as hosted, \
             patch(f'{module}.Context_generator') as rag, \
             patch(f'{module}.complete_graph') as complete, \
             patch(f'{module}.maybe_plot_graph'):
            complete_graph_with_llm(cfg, Mock(), 'sachs')
        client.assert_called_once_with(cfg.llm)
        hosted.assert_not_called()
        self.assertIs(rag.call_args.kwargs['llm'], client.return_value)
        self.assertIs(complete.call_args.args[2], client.return_value)

    def test_hosted_configuration_still_uses_hosted_client(self):
        cfg = OmegaConf.create({
            'llm': {'name': 'gpt-4o', 'temperature': 0, 'max_tries': 1},
            'rag': None, 'dataset': {}, 'completion': {},
        })
        module = 'src.completion.completion_block'
        with patch(f'{module}.LlamaClient') as local, \
             patch(f'{module}.llm_client') as hosted, \
             patch(f'{module}.complete_graph'), \
             patch(f'{module}.maybe_plot_graph'):
            complete_graph_with_llm(cfg, Mock(), 'sachs')
        local.assert_not_called()
        hosted.assert_called_once_with(LLM='gpt-4o', temperature=0, max_tries=1)


if __name__ == '__main__':
    unittest.main()
