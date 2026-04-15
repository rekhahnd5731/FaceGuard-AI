# Contributing to FaceGuard

Thank you for considering contributing! Here are a few guidelines.

## How to contribute

1. **Fork** the repository and clone it locally.
2. Create a **feature branch**: `git checkout -b feature/my-feature`
3. Make your changes — keep commits focused and descriptive.
4. **Test** on Windows 10/11 with a real webcam if possible.
5. Open a **Pull Request** with a clear description of what you changed and why.

## Code style

- Follow PEP 8.
- Use type hints for all function signatures.
- Keep docstrings concise — one-liners for simple functions, multi-line for complex ones.

## Areas where help is welcome

- GUI improvements (settings panel, alert log viewer)
- macOS / Linux lock support (currently simulated)
- Better liveness detection (e.g., challenge-response blink detection)
- Packaging as a standalone `.exe` with PyInstaller
- Unit tests

## Reporting bugs

Open a GitHub Issue with:
- Python version and OS
- Steps to reproduce
- Relevant lines from `logs/faceguard.log`

## Security issues

If you find a security vulnerability, please **do not** open a public issue. Email the maintainer directly instead.
