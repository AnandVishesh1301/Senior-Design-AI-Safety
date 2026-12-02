# Third-party packages and their licenses

Every package in the uv.lock files on `main` and `feat/ppw-sandbox-probes`, with the version the lock file pins. Licenses come from each package's PyPI metadata (the SPDX license expression where the package gives one), and from the project's GitHub license file when PyPI gives none. "Sandbox only" means the package is only in the sandbox branch's lock file. Ethics_Statement.md section 3 explains what each kind of license asks of us.

In total there are 224 packages: 195 permissive, 3 weak copyleft and 26 from NVIDIA with a proprietary or unstated license.

| Package | Version | License | Kind | Lock file |
|---|---|---|---|---|
| agent-detector | 2.0.0 | MIT | Permissive | main and sandbox |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 | Permissive | main and sandbox |
| aiohttp | 3.14.4 | Apache-2.0 AND MIT | Permissive | main and sandbox |
| aiosignal | 1.4.0 | Apache-2.0 | Permissive | main and sandbox |
| annotated-doc | 0.0.5 | MIT | Permissive | main and sandbox |
| annotated-types | 0.8.0 | MIT | Permissive | main and sandbox |
| anthropic | 1.11.0 | MIT | Permissive | main and sandbox |
| anyio | 4.15.1 | MIT | Permissive | main and sandbox |
| apache-tvm-ffi | 0.1.11 | Apache-2.0 | Permissive | main and sandbox |
| astor | 0.8.1 | BSD-3-Clause | Permissive | main and sandbox |
| attrs | 26.1.0 | MIT | Permissive | main and sandbox |
| barriers | 1.2.0 | MIT | Permissive | sandbox only |
| blake3 | 1.0.10 | CC0-1.0 OR Apache-2.0 | Permissive | main and sandbox |
| cachetools | 7.2.1 | MIT | Permissive | main and sandbox |
| cbor2 | 6.1.5 | MIT | Permissive | main and sandbox |
| certifi | 2026.7.22 | MPL-2.0 | Weak copyleft | main and sandbox |
| cffi | 2.1.1 | MIT-0 | Permissive | main and sandbox |
| charset-normalizer | 3.5.2 | MIT | Permissive | main and sandbox |
| click | 8.5.0 | BSD-3-Clause | Permissive | main and sandbox |
| cloudpickle | 3.1.2 | BSD-3-Clause | Permissive | main and sandbox |
| colorama | 0.4.6 | BSD-3-Clause | Permissive | main and sandbox |
| compressed-tensors | 0.17.0 | Apache-2.0 | Permissive | main and sandbox |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause | Permissive | main and sandbox |
| cuda-bindings | 12.9.9 | Apache-2.0 | Permissive | main and sandbox |
| cuda-core | 1.2.1 | Apache-2.0 | Permissive | main and sandbox |
| cuda-pathfinder | 1.8.3 | Apache-2.0 | Permissive | main and sandbox |
| cuda-python | 12.9.7 | LicenseRef-NVIDIA-SOFTWARE-LICENSE | Proprietary or unstated | main and sandbox |
| cuda-tile | 1.6.0 | Apache-2.0 | Permissive | main and sandbox |
| cuda-toolkit | 12.9.1 | LicenseRef-NVIDIA-CUDA-EULA | Proprietary or unstated | main and sandbox |
| datasets | 5.1.0 | Apache-2.0 | Permissive | sandbox only |
| depyf | 0.20.0 | MIT | Permissive | main and sandbox |
| detect-installer | 0.2.1 | 0BSD | Permissive | main and sandbox |
| dill | 0.4.1 | BSD-3-Clause | Permissive | main and sandbox |
| dnspython | 2.8.0 | ISC | Permissive | main and sandbox |
| docstring-parser | 0.18.0 | MIT | Permissive | main and sandbox |
| einops | 0.8.2 | MIT | Permissive | main and sandbox |
| email-validator | 2.3.0 | Unlicense | Permissive | main and sandbox |
| fastapi | 0.136.3 | MIT | Permissive | main and sandbox |
| fastapi-cli | 0.0.32 | MIT | Permissive | main and sandbox |
| fastapi-cloud-cli | 0.26.0 | MIT | Permissive | main and sandbox |
| fastar | 0.12.0 | MIT | Permissive | main and sandbox |
| fastsafetensors | 0.4.0 | Apache-2.0 | Permissive | main and sandbox |
| filelock | 4.0.12 | MIT | Permissive | main and sandbox |
| flashinfer-jit-cache | 0.6.18.post1+cu129 | Apache-2.0 | Permissive | main and sandbox |
| flashinfer-python | 0.6.18.post1 | Apache-2.0 | Permissive | main and sandbox |
| frozenlist | 1.8.0 | Apache-2.0 | Permissive | main and sandbox |
| fsspec | 2026.7.0 | BSD-3-Clause | Permissive | main and sandbox |
| googleapis-common-protos | 1.75.5 | Apache-2.0 | Permissive | main and sandbox |
| grpcio | 1.84.0 | Apache-2.0 | Permissive | main and sandbox |
| h11 | 0.16.0 | MIT | Permissive | main and sandbox |
| hf-xet | 1.6.0 | Apache-2.0 | Permissive | main and sandbox |
| httpcore | 1.0.9 | BSD-3-Clause | Permissive | main and sandbox |
| httpcore2 | 2.13.1 | BSD-3-Clause | Permissive | main and sandbox |
| httptools | 0.8.0 | MIT | Permissive | main and sandbox |
| httpx | 0.28.1 | BSD-3-Clause | Permissive | main and sandbox |
| httpx2 | 2.13.1 | BSD-3-Clause | Permissive | main and sandbox |
| httpx2-jsfetch | 1.0 | BSD-3-Clause | Permissive | main and sandbox |
| huggingface-hub | 1.33.0 | Apache-2.0 | Permissive | main and sandbox |
| humming-kernels | 0.1.12 | Apache-2.0 | Permissive | main and sandbox |
| idna | 3.20 | BSD-3-Clause | Permissive | main and sandbox |
| ijson | 3.5.1 | BSD-3-Clause AND ISC | Permissive | main and sandbox |
| iniconfig | 2.3.0 | MIT | Permissive | main and sandbox |
| instanttensor | 0.2.1 | Apache License | Permissive | main and sandbox |
| interegular | 0.3.3 | MIT | Permissive | main and sandbox |
| jinja2 | 3.1.6 | BSD-3-Clause | Permissive | main and sandbox |
| jiter | 0.17.0 | MIT | Permissive | main and sandbox |
| jmespath | 1.1.0 | MIT | Permissive | main and sandbox |
| joblib | 1.6.0 | BSD-3-Clause | Permissive | sandbox only |
| jsonschema | 4.26.0 | MIT | Permissive | main and sandbox |
| jsonschema-specifications | 2025.9.1 | MIT | Permissive | main and sandbox |
| lark | 1.2.2 | MIT | Permissive | main and sandbox |
| llguidance | 1.7.6 | MIT | Permissive | main and sandbox |
| llvmlite | 0.47.0 | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception | Permissive | main and sandbox |
| lm-format-enforcer | 0.11.3 | MIT | Permissive | main and sandbox |
| loguru | 0.7.3 | MIT | Permissive | main and sandbox |
| markdown-it-py | 4.2.0 | MIT | Permissive | main and sandbox |
| markupsafe | 3.0.4 | BSD-3-Clause | Permissive | main and sandbox |
| mcp | 2.3.0 | MIT | Permissive | main and sandbox |
| mcp-types | 2.3.0 | MIT | Permissive | main and sandbox |
| mdurl | 0.1.2 | MIT | Permissive | main and sandbox |
| mistral-common | 1.12.0 | Apache-2.0 | Permissive | main and sandbox |
| ml-dtypes | 0.6.0 | Apache-2.0 | Permissive | main and sandbox |
| model-hosting-container-standards | 0.1.16 | Apache-2.0 | Permissive | main and sandbox |
| mpmath | 1.3.0 | BSD-3-Clause | Permissive | main and sandbox |
| msgspec | 0.22.0 | BSD-3-Clause | Permissive | main and sandbox |
| multidict | 6.9.1 | Apache-2.0 | Permissive | main and sandbox |
| multiprocess | 0.70.19 | BSD-3-Clause | Permissive | sandbox only |
| narwhals | 2.26.0 | MIT | Permissive | sandbox only |
| nccl4py | 0.6.0 | Apache-2.0 | Permissive | main and sandbox |
| networkx | 3.7 | BSD-3-Clause | Permissive | main and sandbox |
| ninja | 1.13.2 | Apache-2.0 | Permissive | main and sandbox |
| numba | 0.65.0 | BSD-2-Clause | Permissive | main and sandbox |
| numpy | 2.3.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Permissive | main and sandbox |
| nvidia-cublas-cu12 | 12.9.1.4 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-cccl-cu12 | 12.9.27 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-cupti-cu12 | 12.9.79 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-nvcc-cu12 | 12.9.86 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-nvdisasm | 13.4.92 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-nvrtc-cu12 | 12.6.85 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-nvrtc-cu12 | 12.9.86 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-runtime-cu12 | 12.6.77 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cuda-runtime-cu12 | 12.9.79 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cudnn-cu12 | 9.20.0.48 | LicenseRef-NVIDIA-Proprietary (no license in PyPI metadata) | Proprietary or unstated | main and sandbox |
| nvidia-cudnn-frontend | 1.30.0 | Apache-2.0 AND MIT | Permissive | main and sandbox |
| nvidia-cufft-cu12 | 11.4.1.4 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cufile-cu12 | 1.14.1.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-curand-cu12 | 10.3.10.19 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cusolver-cu12 | 11.7.5.82 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cusparse-cu12 | 12.5.10.65 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cusparselt-cu12 | 0.8.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cutlass-dsl | 4.7.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cutlass-dsl-libs-base | 4.7.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cutlass-dsl-libs-core | 4.7.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cutlass-dsl-libs-cu12 | 4.7.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-cutlass-dsl-libs-cu13 | 4.7.1 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-ml-py | 13.615.71 | BSD (PyPI classifier) | Permissive | main and sandbox |
| nvidia-nccl-cu12 | 2.29.7 | NOASSERTION (no license in PyPI metadata) | Proprietary or unstated | main and sandbox |
| nvidia-nvjitlink-cu12 | 12.9.86 | LicenseRef-NVIDIA-Proprietary | Proprietary or unstated | main and sandbox |
| nvidia-nvshmem-cu12 | 3.4.5 | NOASSERTION (no license in PyPI metadata) | Proprietary or unstated | main and sandbox |
| nvidia-nvtx-cu12 | 12.9.79 | Apache-2.0 | Permissive | main and sandbox |
| nvtx | 0.2.15 | Apache-2.0 WITH LLVM-exception | Permissive | main and sandbox |
| openai | 3.24.0 | Apache-2.0 | Permissive | main and sandbox |
| openai-harmony | 0.0.8 | Apache-2.0 | Permissive | main and sandbox |
| opencv-python-headless | 5.0.0.93 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-api | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-http-transport | 0.66b0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-otlp | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-otlp-common | 0.66b0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-otlp-proto-common | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-otlp-proto-grpc | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-exporter-otlp-proto-http | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-proto | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-sdk | 1.45.0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-semantic-conventions | 0.66b0 | Apache-2.0 | Permissive | main and sandbox |
| opentelemetry-semantic-conventions-ai | 0.5.1 | Apache-2.0 | Permissive | main and sandbox |
| outlines-core | 0.2.14 | Apache-2.0 | Permissive | main and sandbox |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | Permissive | main and sandbox |
| pandas | 3.0.6 | BSD 3-Clause License | Permissive | sandbox only |
| partial-json-parser | 0.2.1.1.post7 | MIT | Permissive | main and sandbox |
| pillow | 12.3.0 | MIT-CMU | Permissive | main and sandbox |
| platformdirs | 4.12.3 | MIT | Permissive | sandbox only |
| pluggy | 1.6.0 | MIT | Permissive | main and sandbox |
| prometheus-client | 0.26.0 | Apache-2.0 AND BSD-2-Clause | Permissive | main and sandbox |
| prometheus-fastapi-instrumentator | 8.1.0 | ISC | Permissive | main and sandbox |
| propcache | 0.5.4 | Apache-2.0 | Permissive | main and sandbox |
| protobuf | 7.36.2 | 3-Clause BSD License | Permissive | main and sandbox |
| psutil | 7.2.2 | BSD-3-Clause | Permissive | main and sandbox |
| py-cpuinfo | 9.0.0 | MIT | Permissive | main and sandbox |
| pyarrow | 25.0.1 | Apache-2.0 | Permissive | sandbox only |
| pybase64 | 1.5.1 | BSD-2-Clause | Permissive | main and sandbox |
| pycountry | 26.2.16 | LGPL-2.1-only | Weak copyleft | main and sandbox |
| pycparser | 3.0 | BSD-3-Clause | Permissive | main and sandbox |
| pydantic | 2.13.5 | MIT | Permissive | main and sandbox |
| pydantic-core | 2.46.5 | MIT | Permissive | main and sandbox |
| pydantic-extra-types | 2.11.1 | MIT | Permissive | main and sandbox |
| pydantic-settings | 2.15.0 | MIT | Permissive | main and sandbox |
| pygments | 2.21.0 | BSD-2-Clause | Permissive | main and sandbox |
| pyjwt | 2.15.1 | MIT | Permissive | main and sandbox |
| pynvvideocodec | 2.0.4 | MIT | Permissive | main and sandbox |
| pytest | 9.1.1 | MIT | Permissive | main and sandbox |
| pytest-mock | 3.16.0 | MIT | Permissive | main and sandbox |
| python-dateutil | 2.9.0.post0 | Dual License | Permissive | sandbox only |
| python-dotenv | 1.2.4 | BSD-3-Clause | Permissive | main and sandbox |
| python-json-logger | 4.2.0 | BSD-2-Clause | Permissive | main and sandbox |
| python-multipart | 0.0.32 | Apache-2.0 | Permissive | main and sandbox |
| pywin32 | 312 | PSF | Permissive | main and sandbox |
| pyyaml | 6.0.3 | MIT | Permissive | main and sandbox |
| pyzmq | 27.2.0 | BSD-3-Clause | Permissive | main and sandbox |
| quack-kernels | 0.6.5 | Apache-2.0 | Permissive | main and sandbox |
| rbcl | 1.1.2 | MIT | Permissive | sandbox only |
| referencing | 0.37.0 | MIT | Permissive | main and sandbox |
| regex | 2026.9.29 | Apache-2.0 AND CNRI-Python | Permissive | main and sandbox |
| requests | 2.34.2 | Apache-2.0 | Permissive | main and sandbox |
| rich | 15.0.0 | MIT | Permissive | main and sandbox |
| rich-toolkit | 0.20.5 | MIT | Permissive | main and sandbox |
| rignore | 0.8.1 | MIT | Permissive | main and sandbox |
| rpds-py | 2026.9.1 | MIT | Permissive | main and sandbox |
| ruff | 0.16.10 | MIT | Permissive | main and sandbox |
| safetensors | 0.8.0 | Apache-2.0 | Permissive | main and sandbox |
| scikit-learn | 1.9.1 | BSD-3-Clause | Permissive | sandbox only |
| scipy | 1.18.1 | BSD-3-Clause | Permissive | sandbox only |
| sentencepiece | 0.2.2 | Apache-2.0 | Permissive | main and sandbox |
| sentry-sdk | 2.71.0 | MIT | Permissive | main and sandbox |
| setproctitle | 1.3.8 | BSD-3-Clause | Permissive | main and sandbox |
| setuptools | 80.10.2 | MIT | Permissive | main and sandbox |
| shellingham | 1.5.4 | ISC License | Permissive | main and sandbox |
| six | 1.17.0 | MIT | Permissive | main and sandbox |
| sniffio | 1.3.1 | MIT OR Apache-2.0 | Permissive | main and sandbox |
| sse-starlette | 3.5.0 | BSD-3-Clause | Permissive | main and sandbox |
| starlette | 1.7.0 | BSD-3-Clause | Permissive | main and sandbox |
| supervisor | 4.3.0 | LicenseRef-Repoze (BSD-derived) | Permissive | main and sandbox |
| sympy | 1.14.0 | BSD (PyPI classifier) | Permissive | main and sandbox |
| tabulate | 0.10.0 | MIT | Permissive | main and sandbox |
| threadpoolctl | 3.7.0 | BSD-3-Clause | Permissive | sandbox only |
| tiktoken | 0.14.0 | MIT | Permissive | main and sandbox |
| tilelang | 0.1.12 | MIT | Permissive | main and sandbox |
| tokenizers | 0.23.2 | Apache-2.0 | Permissive | main and sandbox |
| tokenspeed-mla | 0.1.8 | MIT | Permissive | main and sandbox |
| tokenspeed-triton | 3.8.10.post20260920 | MIT | Permissive | main and sandbox |
| torch | 2.13.0+cu129 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT | Permissive | main and sandbox |
| torch-c-dlpack-ext | 0.1.5 | Apache License | Permissive | main and sandbox |
| torchaudio | 2.11.0+cu129 | BSD-2-Clause | Permissive | main and sandbox |
| torchcodec | 0.16.0+cu129 | BSD-3-Clause | Permissive | main and sandbox |
| torchvision | 0.28.0+cu129 | BSD-3-Clause | Permissive | main and sandbox |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | Weak copyleft | main and sandbox |
| transformers | 5.18.0 | Apache-2.0 | Permissive | main and sandbox |
| triton | 3.7.1 | MIT | Permissive | main and sandbox |
| truststore | 0.10.4 | MIT | Permissive | main and sandbox |
| typer | 0.27.2 | MIT | Permissive | main and sandbox |
| typing-extensions | 4.16.0 | PSF-2.0 | Permissive | main and sandbox |
| typing-inspection | 0.4.4 | MIT | Permissive | main and sandbox |
| tzdata | 2026.5 | Apache-2.0 | Permissive | sandbox only |
| urllib3 | 2.8.0 | MIT | Permissive | main and sandbox |
| uvicorn | 0.54.0 | BSD-3-Clause | Permissive | main and sandbox |
| uvloop | 0.23.0 | MIT | Permissive | main and sandbox |
| vllm | 0.30.0+cu129 | Apache-2.0 | Permissive | main and sandbox |
| wandb | 0.30.0 | MIT | Permissive | sandbox only |
| watchfiles | 1.3.0 | MIT | Permissive | main and sandbox |
| websockets | 17.2 | BSD-3-Clause | Permissive | main and sandbox |
| win32-setctime | 1.2.0 | MIT license | Permissive | main and sandbox |
| xgrammar | 0.2.8 | Apache-2.0 | Permissive | main and sandbox |
| xxhash | 4.0.1 | BSD-2-Clause | Permissive | sandbox only |
| yarl | 1.25.1 | Apache-2.0 | Permissive | main and sandbox |
| z3-solver | 4.15.4.0 | MIT | Permissive | main and sandbox |
