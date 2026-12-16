import argparse
import time

import torch

from vllm import LLM, SamplingParams, TokensPrompt
from vllm.config import KVTransferConfig

CPU_CACHE_SIZE_GB = 60
CPU_BLOCK_SIZE = 128
GPU_BLOCK_SIZE = 128
NUM_DECODED_TOKENS_PER_PROMPT = 1

MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
# sizeof(element) * head_size * num_heads * |{k,v}| * layer_count
KV_SIZE_PER_TOKEN = 2 * 128 * 4 * 2 * 48
cpu_bytes_to_use = CPU_CACHE_SIZE_GB << 30
cache_tokens_capacity = cpu_bytes_to_use // KV_SIZE_PER_TOKEN

HIT_PROMPT_SIZE = 10240
MISS_PROMPT_SIZE = 10240
NUM_PROMPTS = 1000
HIT_PERCENTS_TO_TEST = (90,)
PROMPT_SIZES_IN_K_TO_TEST = (1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def main(
    run_ttft,
    run_tput,
    mtier_banks,
    prefix_caching,
    mtier_blocks_per_stripe=1,
    prompt_k=None,
    max_iterations=None,
    hit_percent=None,
):
    prompt_sizes = PROMPT_SIZES_IN_K_TO_TEST if prompt_k is None else (prompt_k,)
    hit_percents = HIT_PERCENTS_TO_TEST if hit_percent is None else (hit_percent,)
    sampling_params = SamplingParams(
        max_tokens=NUM_DECODED_TOKENS_PER_PROMPT,
        detokenize=False,
        ignore_eos=True,
    )
    ktc = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "block_size": CPU_BLOCK_SIZE,
            "cpu_bytes_to_use": cpu_bytes_to_use,
            "num_cpu_blocks": cache_tokens_capacity // CPU_BLOCK_SIZE,
            # Physical storage banks are 1..7. Compute GPU 0 is excluded.
            "bank_id": 1,
            "num_banks": mtier_banks,
            "blocks_per_stripe": mtier_blocks_per_stripe,
        },
    )
    for use_xmem in (False, True):
        print(
            "MODE:",
            "7-bank X-Mem" if use_xmem else "CPU",
            "prompt_k",
            prompt_sizes,
            "prefix_caching",
            prefix_caching,
            "blocks_per_stripe",
            mtier_blocks_per_stripe,
            flush=True,
        )
        llm = LLM(
            model=MODEL,
            block_size=GPU_BLOCK_SIZE,
            enable_prefix_caching=prefix_caching,
            kv_transfer_config=ktc,
            kv_offload_mtier=use_xmem,
            max_model_len=(128 << 10),
            gpu_memory_utilization=0.95,
        )
        if run_ttft:
            max_prompt_size = max(prompt_sizes) << 10
            iterations_count = cache_tokens_capacity // max_prompt_size
            if max_iterations is not None:
                assert max_iterations >= 1
                iterations_count = min(iterations_count, max_iterations)
            for i, prompt_size_k in enumerate(prompt_sizes):
                prompt_size = prompt_size_k << 10
                print("Testing prompt length:", prompt_size_k, "K")
                total_prefill_time = 0
                for j in range(iterations_count):
                    prompt = TokensPrompt(
                        prompt_token_ids=[i] + [j] * (prompt_size - 1)
                    )
                    start_time = time.perf_counter()
                    llm.generate(prompt, sampling_params, use_tqdm=False)
                    total_prefill_time += time.perf_counter() - start_time
                print(
                    "Average prefill time:",
                    int(1000 * total_prefill_time / iterations_count),
                    "ms",
                )
                total_cpu_load_time = 0
                for j in range(iterations_count):
                    prompt = TokensPrompt(
                        prompt_token_ids=[i] + [j] * (prompt_size - 1)
                    )
                    start_time = time.perf_counter()
                    llm.generate(prompt, sampling_params, use_tqdm=False)
                    total_cpu_load_time += time.perf_counter() - start_time
                print(
                    "Average CPU load time:",
                    int(1000 * total_cpu_load_time / iterations_count),
                    "ms",
                )
        if run_tput:
            max_prompt_size = max(HIT_PROMPT_SIZE, MISS_PROMPT_SIZE)
            cache_prompts_capacity = cache_tokens_capacity // max_prompt_size
            # A 100-hit pool needs at least 100 entries to be fully warmed.
            hit_prompts_count = cache_prompts_capacity
            if hit_percents == (100,):
                hit_prompts_count = max(cache_prompts_capacity, NUM_PROMPTS // 100)
            hit_prompts = [
                TokensPrompt(prompt_token_ids=[0] + [i + 3] * (HIT_PROMPT_SIZE - 1))
                for i in range(hit_prompts_count)
            ]
            miss_prompts = [
                TokensPrompt(prompt_token_ids=[1] + [i + 3] * (MISS_PROMPT_SIZE - 1))
                for i in range(NUM_PROMPTS)
            ]
            reset_cache_prompts = [
                TokensPrompt(prompt_token_ids=[2] + [i + 3] * (max_prompt_size - 1))
                for i in range(cache_prompts_capacity)
            ]
            for h in hit_percents:
                hit_indexes = set()
                if h > 0:
                    hit_indexes = {int(i * 100 / h) for i in range(h)}
                assert len(hit_indexes) == h
                prompts = []
                hit_idx = 0
                for i in range(NUM_PROMPTS):
                    if (i % 100) in hit_indexes:
                        prompts.append(hit_prompts[hit_idx])
                        hit_idx = (hit_idx + 1) % hit_prompts_count
                    else:
                        prompts.append(miss_prompts[i])
                # Cache preparation and write settling are outside timed region.
                llm.generate(reset_cache_prompts, sampling_params, use_tqdm=False)
                if h:
                    llm.generate(
                        hit_prompts[:hit_prompts_count], sampling_params, use_tqdm=False
                    )
                time.sleep(1)
                print("Testing hit percent:", h)
                start_time = time.perf_counter()
                outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
                total_time = time.perf_counter() - start_time
                num_tokens = sum(
                    len(x.prompt_token_ids) + len(x.outputs[0].token_ids)
                    for x in outputs
                )
                print(int(num_tokens / total_time), "tokens/sec")
        del llm
        torch.cuda.empty_cache()
        time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prefix-caching", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--mtier-banks", type=int, default=1)
    parser.add_argument("--mtier-blocks-per-stripe", type=int, default=1)
    parser.add_argument("--prompt-k", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--hit-percent", type=int, default=None, choices=range(101))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ttft", action="store_true", default=False)
    group.add_argument("--tput", action="store_true", default=False)
    args = parser.parse_args()
    if args.tput and (args.prompt_k is not None or args.max_iterations is not None):
        parser.error("--prompt-k/--max-iterations are TTFT-only options")
    if args.ttft and args.hit_percent is not None:
        parser.error("--hit-percent is a throughput-only option")
    main(
        args.ttft,
        args.tput,
        args.mtier_banks,
        args.prefix_caching,
        args.mtier_blocks_per_stripe,
        args.prompt_k,
        args.max_iterations,
        args.hit_percent,
    )
