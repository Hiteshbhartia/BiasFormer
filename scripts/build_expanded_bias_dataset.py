"""Compatibility entry point for the canonical four-bias dataset builder."""
try:
    from .build_four_bias_dataset import main
except ImportError:  # direct script execution
    from build_four_bias_dataset import main

if __name__ == "__main__":
    main()
