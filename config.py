"""Reentrant Transformer configuration."""
from dataclasses import dataclass


@dataclass
class ReentrantConfig:
    # Vocabulary
    vocab_size: int = 100277        # tiktoken cl100k_base

    # Model dimensions
    embed_dim: int = 1536           # Divisible by 12, 128
    n_heads: int = 12               # Query heads
    head_dim: int = 128             # Standard (Llama, OLMo 3)
    n_kv_heads: int = 4             # GQA 3:1 (3 Q heads per KV head)
    n_blocks: int = 48              # Transformer blocks
    mlp_intermediate: int = 4096    # 8/3 * 1536, exact SwiGLU dim

    # Sequence
    seq_length: int = 1024          # Extensible via YaRN later

    # RoPE
    rope_theta: float = 500_000.0   # OLMo 3 standard

    # Sliding window attention
    sliding_window: int = 512       # Conservative start (half seq_length)
    swa_pattern: int = 4            # 3 SW + 1 Full per group

    # Block structure
    parallel_blocks: bool = False   # False=sequential (OLMo 3), True=parallel (PaLM)

    # Three-pass state tokens
    n_state_vecs: int = 42          # Continuous state vectors per pass

    # Interleaved cross-attention
    cross_attn_interval: int = 0    # 0=off, 2=every other block (24 layers)

    # Iterative correction (experimental diagnostic)
    max_correction_iterations: int = 0  # 0=off, 1-5 for experimental no_grad iteration

    # Agentic attention
    max_query_rounds: int = 3         # 0=off, 1-3 rounds of targeted refinement
    max_queries_per_round: int = 128  # cap on error positions queried

    # Training
    dropout: float = 0.0            # Zero everywhere (modern standard)
    gradient_checkpointing: bool = True

    # Device
    device: str = "cuda"

    @property
    def n_q_per_kv(self) -> int:
        """Number of query heads per KV head."""
        return self.n_heads // self.n_kv_heads

    @property
    def kv_dim(self) -> int:
        """Total KV projection dimension."""
        return self.n_kv_heads * self.head_dim

    def is_sliding_window_layer(self, layer_idx: int) -> bool:
        """True if this layer uses sliding window attention (3:1 pattern)."""
        return (layer_idx % self.swa_pattern) != (self.swa_pattern - 1)
