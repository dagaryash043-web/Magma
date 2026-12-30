# Security

Magma loads native libraries, compiles GPU kernels and reads model files directly. Run only trusted code, libraries and GGUF files as a standard local user. Use a private cache directory. The server has no authentication or per-user isolation. Loopback clients share the model and prefix cache. Stop it when switching users or processing unrelated sensitive workloads.

To report a problem, use GitHub's private vulnerability reporting option if enabled, or contact the repository owner privately. If no private channel is available, open a public issue requesting one without sensitive details. Include the revision and a minimal synthetic example. Omit weights, prompts from real conversations, credentials and private paths.
