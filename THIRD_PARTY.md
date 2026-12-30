# Third-party components

This source release omits model weights, third-party reference files, compiled kernels and proprietary runtime binaries. The Python implementation calls locally installed AMD HIP, COMGR and rocBLAS libraries. Each external dependency and model has its own terms. The optional comparison script can send synthetic prompts to a separately installed llama.cpp server on loopback. It contains no llama.cpp executable or reference implementation.
