"""Print environment info so all team members can verify identical setup."""
import sys
import torch
import diffusers
import transformers


def main():
    print("=== Environment Verification ===")
    print(f"Python:        {sys.version.split()[0]}")
    print(f"PyTorch:       {torch.__version__}")
    print(f"CUDA avail:    {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version:  {torch.version.cuda}")
        print(f"GPU:           {torch.cuda.get_device_name(0)}")
    print(f"diffusers:     {diffusers.__version__}")
    print(f"transformers:  {transformers.__version__}")
    try:
        import open_clip
        print(f"open_clip:     {open_clip.__version__}")
    except ImportError:
        print("open_clip:     NOT INSTALLED")


if __name__ == "__main__":
    main()
