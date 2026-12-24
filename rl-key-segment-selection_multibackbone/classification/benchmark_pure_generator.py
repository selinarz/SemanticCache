"""Adapt a full DistilBART checkpoint to the vCache generator interface."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
from benchmarks import benchmark_ucloud, keyword_generator_loader
from generation_augmented_selector import SummaryPolicy


class Generator:
    def __init__(self, device, args):
        state = torch.load(args.key_generator_checkpoint, map_location="cpu",
                           weights_only=False, mmap=True)
        self.policy = SummaryPolicy(args.key_generator_model, args.key_generator_max_new_tokens,
                                    pretrained=False)
        self.policy.model.load_state_dict(state["generator"], strict=True)
        self.policy.to(device).eval()
        print("Loaded DistilBART only epoch", state["epoch"], "on", device)
        self.count = 0

    @torch.no_grad()
    def generate(self, prompts, sample=False):
        summaries, _ = self.policy(prompts, sample=False)
        if self.count < 5:
            print("Summary:", repr(summaries[0]))
        self.count += len(prompts)
        return [SimpleNamespace(keywords=[s], error=None) for s in summaries], None


if __name__ == "__main__":
    with patch.object(keyword_generator_loader, "load_keyword_generator", Generator):
        benchmark_ucloud.main()
