W1218 01:19:25.558000 463742 torch/_opaque_base.py:6] torch._opaque_base is deprecated, use torch._custom_class_base instead
W1218 01:19:25.558000 463742 torch/_library/opaque_object.py:288] register_opaque_type is deprecated, use register_custom_class instead
W1218 01:19:25.559000 463742 torch/_library/opaque_object.py:211] typ='value' is deprecated, use typ='constant' instead
PASS_SELECTED: xmem only; loop line replaced in memory only
MODE: 7-bank X-Mem prompt_k (50,) prefix_caching False blocks_per_stripe 1
(MainProcess pid=463742) INFO 12-18 01:19:28 [api_utils.py:286] non-default args: {'max_model_len': 131072, 'block_size': 128, 'enable_prefix_caching': False, 'gpu_memory_utilization': 0.95, 'disable_log_stats': True, 'kv_transfer_config': KVTransferConfig(kv_connector='OffloadingConnector', engine_id='fc286f2a-a215-4c31-bc5b-e58c0756fe97', kv_buffer_device='cuda', kv_buffer_size=1000000000.0, kv_role='kv_both', kv_rank=None, kv_parallel_size=1, kv_ip='127.0.0.1', kv_port=14579, kv_connector_extra_config={'block_size': 128, 'cpu_bytes_to_use': 64424509440, 'num_cpu_blocks': 5120, 'bank_id': 1, 'num_banks': 7, 'blocks_per_stripe': 1}, kv_connector_module_path=None, enable_permute_local_kv=False, kv_load_failure_policy='fail'), 'kv_offload_mtier': True, 'model': 'Qwen/Qwen3-30B-A3B-Instruct-2507'}
(MainProcess pid=463742) WARNING 12-18 01:19:28 [interface.py:1355] Unknown vLLM environment variable detected: VLLM_KV_OFFLOAD_WARMUP_LOAD
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
(MainProcess pid=463742) INFO 12-18 01:19:29 [model.py:699] Resolved architecture: Qwen3MoeForCausalLM
(MainProcess pid=463742) INFO 12-18 01:19:29 [model.py:2109] Using max model len 131072
(MainProcess pid=463742) INFO 12-18 01:19:29 [scheduler.py:308] Chunked prefill is enabled with max_num_batched_tokens=16384.
(MainProcess pid=463742) INFO 12-18 01:19:29 [kernel.py:408] Final IR op priority after setting platform defaults: IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native'])
(EngineCore pid=463903) INFO 12-18 01:19:32 [core.py:129] Initializing a V1 LLM engine (v0.1.dev22121+g796a4ce52.d20261216) with config: model='Qwen/Qwen3-30B-A3B-Instruct-2507', speculative_config=None, tokenizer='Qwen/Qwen3-30B-A3B-Instruct-2507', skip_tokenizer_init=False, tokenizer_mode=auto, revision=main, tokenizer_revision=main, trust_remote_code=False, dtype=torch.bfloat16, max_seq_len=131072, download_dir=None, load_format=auto, tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, decode_context_parallel_size=1, dcp_comm_backend=ag_rs, disable_custom_all_reduce=False, quantization=None, quantization_config=None, enforce_eager=False, aux_output_config=AuxOutputConfig(enable_return_routed_experts=False, max_bytes=None), kv_cache_dtype=auto, device_config=cuda, structured_outputs_config=StructuredOutputsConfig(backend='auto', disable_any_whitespace=False, disable_additional_properties=False, reasoning_parser='', reasoning_parser_plugin='', enable_in_reasoning=False), observability_config=ObservabilityConfig(show_hidden_metrics_for_version=None, otlp_traces_endpoint=None, collect_detailed_traces=None, per_request_spec_decode_metrics='none', kv_cache_metrics=False, kv_cache_metrics_sample=0.01, cudagraph_metrics=False, enable_layerwise_nvtx_tracing=False, enable_mfu_metrics=False, enable_mm_processor_stats=False, enable_logging_iteration_details=False, jit_monitor_mode='warn', jit_monitor_verbose=False), seed=0, served_model_name=Qwen/Qwen3-30B-A3B-Instruct-2507, enable_prefix_caching=False, enable_chunked_prefill=True, pooler_config=None, compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'debug_dump_path': None, 'cache_dir': '', 'compile_cache_save_format': 'binary', 'backend': 'inductor', 'custom_ops': ['+sparse_attn_indexer', 'none'], 'ir_enable_torch_wrap': True, 'splitting_ops': ['vllm::unified_attention_with_output', 'vllm::unified_mla_attention_with_output', 'vllm::mamba_mixer2', 'vllm::mamba_mixer', 'vllm::short_conv', 'vllm::qwen4_exp_ple_short_conv', 'vllm::qwen4_exp_qsa_with_output', 'vllm::linear_attention', 'vllm::qwen_gdn_attention_core', 'vllm::qwen_gdn_attention_core_fused_norm_packed', 'vllm::gdn_attention_core_xpu', 'vllm::olmo_hybrid_gdn_full_forward', 'vllm::sparse_attn_indexer', 'vllm::rocm_aiter_sparse_attn_indexer', 'vllm::deepseek_v4_attention', 'vllm::hpc_rope_norm_forward', 'vllm::unified_kv_cache_update', 'vllm::unified_mla_kv_cache_update'], 'compile_mm_encoder': False, 'cudagraph_mm_encoder': False, 'encoder_cudagraph_token_budgets': [], 'encoder_cudagraph_max_vision_items_per_batch': 0, 'encoder_cudagraph_max_frames_per_batch': None, 'compile_sizes': [], 'compile_ranges_endpoints': [16384], 'inductor_compile_config': {'enable_auto_functionalized_v2': False, 'combo_kernels': True, 'benchmark_combo_kernel': True}, 'inductor_passes': {}, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, 'cudagraph_num_of_warmups': 1, 'cudagraph_capture_sizes': [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512], 'cudagraph_copy_inputs': False, 'cudagraph_specialize_lora': True, 'use_inductor_graph_partition': False, 'pass_config': {'fuse_norm_quant': False, 'fuse_act_quant': False, 'fuse_attn_quant': False, 'enable_sp': False, 'fuse_gemm_comms': False, 'enable_qk_norm_rope_fusion': False, 'fuse_rope_kvcache_cat_mla': False, 'fuse_act_padding': False, 'fuse_qk_norm_rope_kvcache': False}, 'max_cudagraph_capture_size': 512, 'dynamic_shapes_config': {'type': <DynamicShapesType.BACKED: 'backed'>, 'evaluate_guards': False, 'assume_32_bit_indexing': False}, 'local_cache_dir': None, 'fast_moe_cold_start': False, 'static_all_moe_layers': []}, kernel_config=KernelConfig(ir_op_priority=IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native']), enable_flashinfer_autotune=True, enable_cutedsl_warmup=True, enable_jit_warmup=True, moe_backend='auto', sparse_indexer_topk_backend='auto', linear_backend='auto', linear_backend_per_quant=None)
(EngineCore pid=463903) INFO 12-18 01:19:32 [parallel_state.py:1825] world_size=1 rank=0 local_rank=0 distributed_init_method=file:///tmp/vllm_dist_f27f3ee6ecb9464589fe8b561611bc62 backend=nccl
(EngineCore pid=463903) INFO 12-18 01:19:32 [parallel_state.py:2269] rank 0 in world size 1 is assigned as DP rank 0, PP rank 0, PCP rank 0, TP rank 0, ETP rank 0, EP rank 0, EPLB rank N/A
(EngineCore pid=463903) INFO 12-18 01:19:32 [gpu_worker.py:479] Using V2 Model Runner
(EngineCore pid=463903) INFO 12-18 01:19:34 [model_runner.py:375] Loading model from scratch...
(EngineCore pid=463903) INFO 12-18 01:19:34 [rocm.py:797] Found incompatible backend(s) [TURBOQUANT] with AttentionType.DECODER. Overriding with TRITON_ATTN out of potential backends: ['TRITON_ATTN'].
(EngineCore pid=463903) INFO 12-18 01:19:34 [unquantized.py:364] Using TRITON Unquantized MoE backend out of potential backends: ['ROCm AITER', 'TRITON', 'BATCHED_TRITON'].
(EngineCore pid=463903) WARNING 12-18 01:19:34 [compilation.py:1350] Op 'sparse_attn_indexer' doesn't exist (or wasn't imported/registered), enabling with '+sparse_attn_indexer' has no effect
(EngineCore pid=463903) INFO 12-18 01:19:34 [weight_utils.py:1063] Filesystem type for checkpoints: OVERLAY. Checkpoint size: 56.87 GiB. Available RAM: 197.62 GiB.
(EngineCore pid=463903) INFO 12-18 01:19:34 [weight_utils.py:1086] Auto-prefetch is disabled because the filesystem (OVERLAY) is not a recognized network FS (NFS/Lustre). If you want to force prefetching, start vLLM with --safetensors-load-strategy=prefetch.
Loading safetensors checkpoint shards:   0% Completed | 0/16 [00:00<?, ?it/s]
Loading safetensors checkpoint shards:   6% Completed | 1/16 [00:00<00:04,  3.30it/s]
Loading safetensors checkpoint shards:  12% Completed | 2/16 [00:00<00:04,  3.21it/s]
Loading safetensors checkpoint shards:  19% Completed | 3/16 [00:00<00:04,  3.07it/s]
Loading safetensors checkpoint shards:  25% Completed | 4/16 [00:01<00:03,  3.11it/s]
Loading safetensors checkpoint shards:  31% Completed | 5/16 [00:01<00:03,  3.06it/s]
Loading safetensors checkpoint shards:  38% Completed | 6/16 [00:01<00:03,  3.05it/s]
Loading safetensors checkpoint shards:  44% Completed | 7/16 [00:02<00:02,  3.04it/s]
Loading safetensors checkpoint shards:  50% Completed | 8/16 [00:02<00:02,  3.02it/s]
Loading safetensors checkpoint shards:  56% Completed | 9/16 [00:02<00:02,  3.01it/s]
Loading safetensors checkpoint shards:  62% Completed | 10/16 [00:03<00:01,  3.04it/s]
Loading safetensors checkpoint shards:  69% Completed | 11/16 [00:03<00:01,  3.05it/s]
Loading safetensors checkpoint shards:  75% Completed | 12/16 [00:03<00:01,  3.06it/s]
Loading safetensors checkpoint shards:  81% Completed | 13/16 [00:04<00:00,  3.06it/s]
Loading safetensors checkpoint shards:  88% Completed | 14/16 [00:04<00:00,  3.08it/s]
Loading safetensors checkpoint shards:  94% Completed | 15/16 [00:04<00:00,  3.11it/s]
Loading safetensors checkpoint shards: 100% Completed | 16/16 [00:04<00:00,  3.88it/s]
Loading safetensors checkpoint shards: 100% Completed | 16/16 [00:04<00:00,  3.21it/s]

(EngineCore pid=463903) INFO 12-18 01:19:39 [default_loader.py:484] Loading weights took 5.00 seconds
(EngineCore pid=463903) INFO 12-18 01:19:39 [unquantized.py:504] Using MoEPrepareAndFinalizeNoDPEPModular
(EngineCore pid=463903) INFO 12-18 01:19:39 [unquantized.py:505] Using TritonExperts MoE backend
(EngineCore pid=463903) INFO 12-18 01:19:40 [model_runner.py:407] Model loading took 56.93 GiB memory and 7.261303 seconds
(EngineCore pid=463903) INFO 12-18 01:19:40 [torch_utils.py:286] Reducing Torch threads from 192 to 1 for serving. Set OMP_NUM_THREADS in the external environment to override.
(EngineCore pid=463903) INFO 12-18 01:19:40 [utils.py:343] Using LBHNC KV cache layout.
(EngineCore pid=463903) INFO 12-18 01:19:41 [caching.py:342] reconstructed serializable fn from standalone compile artifacts. num_artifacts=3 num_submods=49
(EngineCore pid=463903) INFO 12-18 01:19:42 [decorators.py:312] Directly load AOT compilation from path /home/ubuntu/.cache/vllm/torch_compile_cache/torch_aot_compile/55b027aa4eef7216f3ff16c38d320efd2dc580754fc11bbfbd647b4a688383d0/rank_0_0/model
(EngineCore pid=463903) INFO 12-18 01:19:42 [monitor.py:53] torch.compile took 0.08 s in total
(EngineCore pid=463903) WARNING 12-18 01:19:45 [fused_moe.py:1163] Using default MoE config. Performance might be sub-optimal! Config file not found at /home/ubuntu/joontaek/vllm_xmem/vllm/model_executor/layers/fused_moe/configs/E=128,N=768,device_name=AMD_Instinct_MI355X_VF.json
/tmp/mtier-verify/vllm-env/lib/python3.12/site-packages/triton/knobs.py:504: UserWarning: TRITON_DEFAULT_FP_FUSION is unset: defaulting to FP fusion ENABLED for backward compatibility in Triton 3.9. The default will change to DISABLED in Triton 3.10; set TRITON_DEFAULT_FP_FUSION=1 to keep fusion enabled or =0 to adopt the new default early and silence this warning.
  warn_once(FP_FUSION_DEFAULT_WARNING)
(EngineCore pid=463903) INFO 12-18 01:19:45 [monitor.py:81] Initial profiling/warmup run took 3.36 s
Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]Capturing CUDA graphs (PIECEWISE):   4%|▍         | 2/51 [00:00<00:03, 13.22it/s]Capturing CUDA graphs (PIECEWISE):   8%|▊         | 4/51 [00:00<00:03, 14.06it/s]Capturing CUDA graphs (PIECEWISE):  12%|█▏        | 6/51 [00:00<00:03, 14.77it/s]Capturing CUDA graphs (PIECEWISE):  16%|█▌        | 8/51 [00:00<00:02, 15.25it/s]Capturing CUDA graphs (PIECEWISE):  20%|█▉        | 10/51 [00:00<00:02, 15.41it/s]Capturing CUDA graphs (PIECEWISE):  24%|██▎       | 12/51 [00:00<00:02, 15.66it/s]Capturing CUDA graphs (PIECEWISE):  27%|██▋       | 14/51 [00:00<00:02, 15.92it/s]Capturing CUDA graphs (PIECEWISE):  31%|███▏      | 16/51 [00:01<00:02, 16.07it/s]Capturing CUDA graphs (PIECEWISE):  35%|███▌      | 18/51 [00:01<00:02, 16.03it/s]Capturing CUDA graphs (PIECEWISE):  39%|███▉      | 20/51 [00:01<00:01, 16.06it/s]Capturing CUDA graphs (PIECEWISE):  43%|████▎     | 22/51 [00:01<00:01, 16.10it/s]Capturing CUDA graphs (PIECEWISE):  47%|████▋     | 24/51 [00:01<00:01, 16.15it/s]Capturing CUDA graphs (PIECEWISE):  51%|█████     | 26/51 [00:01<00:01, 16.21it/s]Capturing CUDA graphs (PIECEWISE):  55%|█████▍    | 28/51 [00:01<00:01, 16.22it/s]Capturing CUDA graphs (PIECEWISE):  59%|█████▉    | 30/51 [00:01<00:01, 16.22it/s]Capturing CUDA graphs (PIECEWISE):  63%|██████▎   | 32/51 [00:02<00:01, 16.29it/s]Capturing CUDA graphs (PIECEWISE):  67%|██████▋   | 34/51 [00:02<00:01, 16.21it/s]Capturing CUDA graphs (PIECEWISE):  71%|███████   | 36/51 [00:02<00:00, 16.31it/s]Capturing CUDA graphs (PIECEWISE):  75%|███████▍  | 38/51 [00:02<00:00, 16.25it/s]Capturing CUDA graphs (PIECEWISE):  78%|███████▊  | 40/51 [00:02<00:00, 16.36it/s]Capturing CUDA graphs (PIECEWISE):  82%|████████▏ | 42/51 [00:02<00:00, 16.34it/s]Capturing CUDA graphs (PIECEWISE):  86%|████████▋ | 44/51 [00:02<00:00, 16.44it/s]Capturing CUDA graphs (PIECEWISE):  90%|█████████ | 46/51 [00:02<00:00, 15.92it/s]Capturing CUDA graphs (PIECEWISE):  94%|█████████▍| 48/51 [00:03<00:00, 16.06it/s]Capturing CUDA graphs (PIECEWISE):  98%|█████████▊| 50/51 [00:03<00:00, 16.61it/s]Capturing CUDA graphs (PIECEWISE): 100%|██████████| 51/51 [00:03<00:00, 16.04it/s]
Capturing CUDA graphs (FULL):   0%|          | 0/2 [00:00<?, ?it/s]Capturing CUDA graphs (FULL): 100%|██████████| 2/2 [00:00<00:00, 20.83it/s]
(EngineCore pid=463903) INFO 12-18 01:19:51 [model_runner.py:1087] Graph capturing finished in 4 secs, took 5.11 GiB
(EngineCore pid=463903) INFO 12-18 01:19:52 [gpu_worker.py:692] Available KV cache memory: 207.22 GiB
(EngineCore pid=463903) INFO 12-18 01:19:52 [gpu_worker.py:707] CUDA graph memory profiling is enabled (default since v0.21.0). The current --gpu-memory-utilization=0.9500 is equivalent to --gpu-memory-utilization=0.9320 without CUDA graph memory profiling. To maintain the same effective KV cache size as before, increase --gpu-memory-utilization to 0.9680. To disable, set VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0.
(EngineCore pid=463903) INFO 12-18 01:19:52 [kv_cache_utils.py:2464] GPU KV cache size: 2,263,296 tokens, Maximum concurrency for 131,072 tokens per request: 17.27x
(EngineCore pid=463903) INFO 12-18 01:19:52 [factory.py:62] Creating v1 connector with name: OffloadingConnector and engine_id: fc286f2a-a215-4c31-bc5b-e58c0756fe97
(EngineCore pid=463903) WARNING 12-18 01:19:52 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.
(EngineCore pid=463903) INFO 12-18 01:19:52 [factory.py:57] Creating offloading spec with name: XMemOffloadingSpec
(EngineCore pid=463903) INFO 12-18 01:19:53 [spec.py:57] Creating XMemOffloadingWorker: 5120 chunks on MTier banks 1..7, 1 blocks/stripe
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 1
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 2
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 3
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 4
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 5
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 6
Allocating remote memory for shape torch.Size([732, 262144]), dtype torch.int8, size 191889408 bytes on MTier bank 0
(EngineCore pid=463903) INFO 12-18 01:19:53 [gpu_worker.py:829] KV offload load path warmed up (7 chunk(s))
(EngineCore pid=463903) INFO 12-18 01:19:53 [kernel_warmup.py:172] JIT kernel warmup starting.
JIT kernel warmup (100 compile keys):   0%|          | 0/4 [00:00<?, ?kernel/s]JIT kernel warmup (100 compile keys): 100%|██████████| 4/4 [00:00<00:00, 71.10kernel/s, _DecoratedTritonJitKernel (16 keys)]
(EngineCore pid=463903) INFO 12-18 01:19:53 [kernel_warmup.py:185] JIT kernel warmup finished in 0.17s.
(EngineCore pid=463903) INFO 12-18 01:19:53 [ll_bf16.py:30] cuteDSL (CUTLASS Python) not available, ll_bf16_gemm disabled
Capturing CUDA graphs (PIECEWISE):   0%|          | 0/51 [00:00<?, ?it/s]Capturing CUDA graphs (PIECEWISE):   2%|▏         | 1/51 [00:04<04:06,  4.93s/it]Capturing CUDA graphs (PIECEWISE):   6%|▌         | 3/51 [00:05<01:03,  1.33s/it]Capturing CUDA graphs (PIECEWISE):  10%|▉         | 5/51 [00:05<00:31,  1.47it/s]Capturing CUDA graphs (PIECEWISE):  14%|█▎        | 7/51 [00:05<00:18,  2.38it/s]Capturing CUDA graphs (PIECEWISE):  18%|█▊        | 9/51 [00:05<00:12,  3.48it/s]Capturing CUDA graphs (PIECEWISE):  22%|██▏       | 11/51 [00:05<00:08,  4.76it/s]Capturing CUDA graphs (PIECEWISE):  25%|██▌       | 13/51 [00:05<00:06,  6.17it/s]Capturing CUDA graphs (PIECEWISE):  29%|██▉       | 15/51 [00:05<00:04,  7.64it/s]Capturing CUDA graphs (PIECEWISE):  33%|███▎      | 17/51 [00:05<00:03,  9.07it/s]Capturing CUDA graphs (PIECEWISE):  37%|███▋      | 19/51 [00:06<00:03, 10.38it/s]Capturing CUDA graphs (PIECEWISE):  41%|████      | 21/51 [00:06<00:02, 11.47it/s]Capturing CUDA graphs (PIECEWISE):  45%|████▌     | 23/51 [00:06<00:02, 12.34it/s]Capturing CUDA graphs (PIECEWISE):  49%|████▉     | 25/51 [00:06<00:02, 12.88it/s]Capturing CUDA graphs (PIECEWISE):  53%|█████▎    | 27/51 [00:06<00:01, 13.27it/s]Capturing CUDA graphs (PIECEWISE):  57%|█████▋    | 29/51 [00:06<00:01, 13.61it/s]Capturing CUDA graphs (PIECEWISE):  61%|██████    | 31/51 [00:06<00:01, 13.82it/s]Capturing CUDA graphs (PIECEWISE):  65%|██████▍   | 33/51 [00:07<00:01, 13.93it/s]Capturing CUDA graphs (PIECEWISE):  69%|██████▊   | 35/51 [00:07<00:01, 13.94it/s]Capturing CUDA graphs (PIECEWISE):  73%|███████▎  | 37/51 [00:07<00:01, 13.99it/s]Capturing CUDA graphs (PIECEWISE):  76%|███████▋  | 39/51 [00:07<00:00, 14.04it/s]Capturing CUDA graphs (PIECEWISE):  80%|████████  | 41/51 [00:07<00:00, 14.22it/s]Capturing CUDA graphs (PIECEWISE):  84%|████████▍ | 43/51 [00:07<00:00, 14.31it/s]Capturing CUDA graphs (PIECEWISE):  88%|████████▊ | 45/51 [00:07<00:00, 14.39it/s]Capturing CUDA graphs (PIECEWISE):  92%|█████████▏| 47/51 [00:08<00:00, 14.51it/s]Capturing CUDA graphs (PIECEWISE):  96%|█████████▌| 49/51 [00:08<00:00, 14.79it/s]Capturing CUDA graphs (PIECEWISE): 100%|██████████| 51/51 [00:08<00:00, 15.31it/s]Capturing CUDA graphs (PIECEWISE): 100%|██████████| 51/51 [00:08<00:00,  6.13it/s]
Capturing CUDA graphs (FULL):   0%|          | 0/51 [00:00<?, ?it/s]Capturing CUDA graphs (FULL):   4%|▍         | 2/51 [00:00<00:02, 19.40it/s]Capturing CUDA graphs (FULL):   8%|▊         | 4/51 [00:00<00:02, 19.55it/s]Capturing CUDA graphs (FULL):  12%|█▏        | 6/51 [00:00<00:02, 19.16it/s]Capturing CUDA graphs (FULL):  16%|█▌        | 8/51 [00:00<00:02, 19.37it/s]Capturing CUDA graphs (FULL):  20%|█▉        | 10/51 [00:00<00:02, 19.41it/s]Capturing CUDA graphs (FULL):  24%|██▎       | 12/51 [00:00<00:02, 19.46it/s]Capturing CUDA graphs (FULL):  29%|██▉       | 15/51 [00:00<00:01, 19.89it/s]Capturing CUDA graphs (FULL):  33%|███▎      | 17/51 [00:00<00:01, 19.86it/s]Capturing CUDA graphs (FULL):  37%|███▋      | 19/51 [00:00<00:01, 19.65it/s]Capturing CUDA graphs (FULL):  41%|████      | 21/51 [00:01<00:01, 19.40it/s]Capturing CUDA graphs (FULL):  45%|████▌     | 23/51 [00:01<00:01, 19.26it/s]Capturing CUDA graphs (FULL):  49%|████▉     | 25/51 [00:01<00:01, 19.19it/s]Capturing CUDA graphs (FULL):  53%|█████▎    | 27/51 [00:01<00:01, 19.24it/s]Capturing CUDA graphs (FULL):  57%|█████▋    | 29/51 [00:01<00:01, 19.41it/s]Capturing CUDA graphs (FULL):  61%|██████    | 31/51 [00:01<00:01, 19.52it/s]Capturing CUDA graphs (FULL):  65%|██████▍   | 33/51 [00:01<00:00, 19.59it/s]Capturing CUDA graphs (FULL):  69%|██████▊   | 35/51 [00:01<00:00, 19.55it/s]Capturing CUDA graphs (FULL):  73%|███████▎  | 37/51 [00:01<00:00, 19.57it/s]Capturing CUDA graphs (FULL):  76%|███████▋  | 39/51 [00:01<00:00, 19.62it/s]Capturing CUDA graphs (FULL):  82%|████████▏ | 42/51 [00:02<00:00, 19.98it/s]Capturing CUDA graphs (FULL):  88%|████████▊ | 45/51 [00:02<00:00, 20.18it/s]Capturing CUDA graphs (FULL):  94%|█████████▍| 48/51 [00:02<00:00, 20.34it/s]Capturing CUDA graphs (FULL): 100%|██████████| 51/51 [00:02<00:00, 21.50it/s]Capturing CUDA graphs (FULL): 100%|██████████| 51/51 [00:02<00:00, 19.92it/s]
(EngineCore pid=463903) INFO 12-18 01:20:06 [model_runner.py:1087] Graph capturing finished in 12 secs, took 5.16 GiB
(EngineCore pid=463903) INFO 12-18 01:20:06 [gpu_worker.py:892] CUDA graph pool memory: 5.16 GiB (actual), 5.18 GiB (estimated), difference: 0.02 GiB (0.4%).
(EngineCore pid=463903) INFO 12-18 01:20:06 [gpu_worker.py:955] Free memory on device (287.13/287.69 GiB) on startup. Desired GPU memory utilization is (0.95, 273.3 GiB). Actual usage is 60.23 GiB for consumed memory (weights + non-torch), 5.85 GiB for peak activation, and 5.16 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=216797684839` (201.91 GiB) to fit into requested memory, or `--kv-cache-memory=231643004416` (215.73 GiB) to fully utilize gpu memory. Current kv cache memory in use is 207.22 GiB.
(EngineCore pid=463903) INFO 12-18 01:20:06 [jit_monitor.py:84] Kernel JIT monitor activated; monitored JIT compilations during inference will use mode=warn.
(EngineCore pid=463903) INFO 12-18 01:20:06 [core.py:373] init engine (profile, create kv cache, warmup model) took 25.95 s (compilation: 0.08 s)
(EngineCore pid=463903) INFO 12-18 01:20:06 [factory.py:62] Creating v1 connector with name: OffloadingConnector and engine_id: fc286f2a-a215-4c31-bc5b-e58c0756fe97
(EngineCore pid=463903) WARNING 12-18 01:20:06 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.
(EngineCore pid=463903) INFO 12-18 01:20:06 [factory.py:57] Creating offloading spec with name: XMemOffloadingSpec
(EngineCore pid=463903) INFO 12-18 01:20:06 [kernel.py:408] Final IR op priority after setting platform defaults: IrOpPriorityConfig(rms_norm=['native'], fused_add_rms_norm=['native'], gelu_and_mul_sparse=['native'])
(MainProcess pid=463742) INFO 12-18 01:20:07 [hf.py:646] Detected the chat template content format to be 'string'. You can set `--chat-template-content-format` to override this.
Testing prompt length: 50 K
(EngineCore pid=463903) WARNING 12-18 01:20:07 [jit_monitor.py:140] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/config.
Average prefill time: 6692 ms
Average CPU load time: 72 ms
(MainProcess pid=463742) INFO 12-18 01:21:29 [utils.py:638] [shutdown] Process manager: send sigterm to process EngineCore
(EngineCore pid=463903) INFO 12-18 01:21:29 [core.py:1409] [shutdown] EngineCore: trigger received signal=SIGTERM
(EngineCore pid=463903) INFO 12-18 01:21:29 [core.py:1558] [shutdown] EngineCore: start mode=abort timeout=0s
(EngineCore pid=463903) INFO 12-18 01:21:29 [core.py:1589] [shutdown] EngineCore: request processing complete; starting resource teardown
(EngineCore pid=463903) INFO 12-18 01:21:29 [core.py:1422] [shutdown] EngineCore: exiting busy loop
EXIT 0
