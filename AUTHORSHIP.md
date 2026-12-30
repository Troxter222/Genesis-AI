# About Genesis AI

I started Genesis AI to find out whether a language model could independently discover how neural networks work.

Ali Sultonov (Troxter222) · 30 December 2026

## Verify the original files

The signature covers the checksums of the files in the initial snapshot. To check that you have the same files, first confirm the SSH key fingerprint against a copy you trust.

```text
SHA256:8ZmJaTLwRB9MjagRFw+nlP6A0wUJjt1RuwQ0O0oS49I
```

From the root of the original checkout on Linux, run

```sh
ssh-keygen -Y verify -f docs/allowed_signers -I Troxter222 -n genesis-ai -s SHA256SUMS.sig < SHA256SUMS &&
sha256sum -c SHA256SUMS
```

The signature links the files to a key. It can't independently establish who held the key or when the files were written.
