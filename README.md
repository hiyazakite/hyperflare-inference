## KV-Staging Fork (`kv-staging`)

This fork of `NVIDIA/hyperflare-inference` pairs with
[`hiyazakite/hyperflare-recipes`](https://github.com/hiyazakite/hyperflare-recipes)
(`kv-staging` branch) to keep sparse prefill and decode throughput high under
`--kv-cache-extend` when KV cache spills from VRAM into host RAM.

### Engine changes in this repository

- **Device staging range (`CacheContract.kv_staging`, Protobuf field 16):**
  declares a page-id range `[first_page, first_page + pages)`, arenas of
  unpinned `KV_PAGES` planes sharing one device CUDA VMM buffer over that range,
  and an eight-byte `kv_device_pages` execution buffer. After cache allocation,
  Helios writes each rank's device-backed page count into that buffer so
  captured graphs distinguish VRAM pages from host-RAM pages without Python or
  host callbacks.
- **Lifecycle and validation:** caps admissible KV extent below `first_page`,
  deducts arena buffers from each rank's device budget before sizing device and
  host tiers, tracks staging chunks in each plane's physical plan across sleep
  and wake remapping, and rejects invalid declarations (empty or duplicate
  arenas, unknown/pinned/non-`KV_PAGES` planes, mixed unit sizes, out-of-bounds
  or unaligned ranges, and replicated multi-rank caches).
- **Tests:** 21 `helios` `staging` unit tests pass (`cargo test --locked --release --manifest-path helios/Cargo.toml --features runtime-core --lib staging`); the replicated shared-cache test in `helios/src/runtime_core/cache_memory.rs` passes `&[]` for the staging slice parameter.

### Measured SM120 results (paired stack)

Measured on 1× RTX PRO 6000 Blackwell (96 GB, SM120, 300 W) serving exported
cores via `flare run` with `--kv-cache-extend`, paired with
[`hiyazakite/hyperflare-recipes`](https://github.com/hiyazakite/hyperflare-recipes)
(`kv-staging`) and FlashInfer `040a51d9`:

| Model & export config | Serving cache (`--memory-limit`) | Workload | Prefill | Decode | Key GPU / quality metrics |
|---|---|---|---:|---:|---|
| **Qwen3.8-Flash-Next 512K** (`--expert-scale-compression csf`, vision ON; core `gb202-tp1-202612222159`) | `16,128` VRAM pages (`1,032,192` tok, `+31.9%` vs `12,224` uncompressed) + `54,185` host pages (`-2G`, extend `4500k`) | `C=8 × 32K` (`bench_kv_ram.py`, 384 dec, 0% spill) | `11,715 tok/s` (`+21.5%` vs `9,645` unstaged) | **`717.6 tok/s`** all-8 steady | `b8,w6` `26.35 ms`; `8/8` needle PASS |
| Same Qwen3.8 CSF core | Same | `C=8 × 256K` (`bench_kv_ram.py`, 384 dec) | `10,326 tok/s` | **`469.7 tok/s`** all-8 steady (`+29.8%` vs `361.9` unstaged) | `b8,w6` `38.38 ms`; `0` promotions, `0` preemptions; `8/8` needle PASS |
| Same Qwen3.8 CSF core | Same | `C=8 × 256K` (`bench_c8_decode.py`, seed `c8decode256k`, 1024 dec, ~100% cached) | `201.2s` pure prefill | **`504.1 tok/s`** all-8 agg (`63.0 tok/s` per-req mean) | `b8,w6` `40.65 ms`; MTP acc `51.6%` (`5,032/9,745`) |
| **Mistral 5 Nano 1M** (`--gdp-quantization mxfp8 --draft-head-quantization nvfp4 --mtp-draft-tokens 7 --mtp-local-window 2048`; core `gb202-tp1-202612221958`) | `84,864` VRAM pages (`5,431,296` tok, `+46.5%` vs `57,920` without `--mtp-local-window 2048`) + `40,136` host pages (`-2078M`, extend `8M`) | `C=8 × 950K` (`bench_c8_decode.py`, seed `c8decode950k`, 1024 dec, 100% cached) | `591.3s` (`12,852 tok/s`; vs `850.1s` row-staged, `2,520 tok/s` unstaged) | **`447.8 tok/s`** all-8 agg (`56.0 tok/s` per-req mean; `+32.3%` vs `338.4` baseline, `+11.8%` vs `400.5` row-staged) | MTP acc `54.6%`; `b8,w2` `29.70 ms`, `b8,w4` `39.86 ms` (vs `53.35 ms` baseline) |

**Limitations:** Single-GPU SM120 runs with one measurement per configuration.
Results reflect the combined stack (engine + recipes + FlashInfer `040a51d9` +
export flags listed above). Multi-rank TP and SM103/SM121 execution are
untested.

---

<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

NVIDIA Hyperflare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs,
built for long conversations, coding agents, and repeated tool use. Its goal is to make
the memory, bandwidth, and compute in workstations and compact systems such
as DGX Spark go further, while keeping generation responsive.

**Run a prepared model:** follow the [serving quickstart](QUICKSTART.md) for a
single machine or a cluster managed through Orbit. Serving requires no Python
or Ignition.

The design rests on a few principles:

- **Embrace the standard PyTorch ecosystem at build time; serve from Rust.**
  Ignition uses PyTorch, Transformers, and FlashInfer/b12x to load models,
  tune kernels, compile forwards, and capture CUDA graphs into a runtime core.
  Helios, the Rust runtime, serves that core without Python. Compilation and
  graph capture finish before serving.

- **Build on the model ecosystem.** Reuse canonical model implementations
  wherever their dataflow fits, and specialize the parts that need different
  layouts or execution. Model development keeps the tools and libraries that
  make the Python ecosystem productive.

- **Make memory and state explicit.** Plan buffers and execution capacities
  ahead of time. Treat conversation state—including recurrent state alongside
  KV caches—as a whole, so reuse, branching, and resuming preserve it correctly.

- **Keep the runtime small and shared.** Model recipes own model computation;
  the runtime owns scheduling, cache storage, and request handling. Core
  Ignition in this repository provides the recipe-free preparation library and
  CLI runner; official model recipes and reusable b12x model components live in
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
  A focused hardware and kernel stack keeps those boundaries manageable.

[vLLM](https://docs.vllm.ai/en/latest/) covers a much broader range of models,
hardware, and deployment patterns. Hyperflare trades that breadth for a focused
serving contract around selected models and local workloads. Hyperflare is not, and
will never be, a replacement for production inference engines like vLLM.

Think of Hyperflare as a specialized option when its hardware and model coverage
fit your machine.

To prepare a core from a checkpoint, follow [model preparation](docs/model-preparation.md)
and the official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
For native Windows development and serving prebuilt model cores, follow
[Windows serving](docs/windows.md#build-and-test-on-windows).
See the [CLI guide](docs/cli-design.md) for configuration, the
[core principles](docs/core-principles.md) for the architectural boundary, and
[runtime core design](docs/runtime-core-design.md) and
[GPU prefix cache](docs/gpu-prefix-cache.md) for runtime architecture.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
