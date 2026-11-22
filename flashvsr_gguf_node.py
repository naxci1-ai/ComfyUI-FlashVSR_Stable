"""
FlashVSR GGUF Loader Node for ComfyUI
======================================
ComfyUI node for loading FlashVSR models in GGUF format with automatic 5D tensor reshaping.

This loader handles GGUF files that contain flattened 5D tensors (required due to GGUF's 4D limitation).
It automatically detects and reshapes tensors using metadata stored in the GGUF file.
"""

import os
import torch
import folder_paths

# Auto-download source for GGUF models: the user's own HuggingFace repo,
# stored as a dataset repo. The GGUF Loader offers this file in the dropdown
# and downloads it on execution when it is missing locally.
GGUF_HF_REPO = "Nexus24/FlashVSR"
GGUF_HF_FILENAME = "FlashVSR_v1.1_Q8.gguf"
# Exact size of FlashVSR_v1.1_Q8.gguf on HuggingFace (verified via HF API, 2026-11-22).
# Used for safe-download integrity checking; only enforced for this known file.
GGUF_HF_EXPECTED_SIZE = 2838044704
GGUF_MAGIC = b"GGUF"
GGUF_DOWNLOAD_RETRIES = 3

try:
    from .src.models.utils import load_state_dict
    from .src.models.model_manager import ModelManager
except ImportError:
    from src.models.utils import load_state_dict
    from src.models.model_manager import ModelManager


def verify_gguf_file(path, expected_size=None):
    """
    Verify a GGUF file is intact before trusting it.

    Checks (when applicable):
      1. exact file size against the known-good HuggingFace size (no truncated downloads)
      2. GGUF magic header in the first 4 bytes (not an HTML error page / partial junk)

    Returns (ok: bool, reason: str).
    """
    try:
        actual_size = os.path.getsize(path)
    except OSError as e:
        return False, f"cannot stat file: {e}"

    if expected_size is not None and actual_size != expected_size:
        return False, f"size mismatch: got {actual_size} bytes, expected {expected_size} (truncated or corrupt download?)"

    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError as e:
        return False, f"cannot read file: {e}"

    if magic != GGUF_MAGIC:
        return False, f"not a valid GGUF file (header magic is {magic!r}, expected {GGUF_MAGIC!r})"

    return True, "ok"


def download_gguf_from_hf(model_path, filename=GGUF_HF_FILENAME):
    """
    Safely download a FlashVSR GGUF from the user's HuggingFace repo into model_path.

    Safety measures:
      - resumes interrupted downloads (hf_hub_download keeps .incomplete parts)
      - retries up to GGUF_DOWNLOAD_RETRIES times on network/verification failures
      - verifies every result: exact expected size (for the known file) + GGUF magic header
      - removes corrupt/partial files before re-downloading
      - reuses an already-present file only if it passes verification

    Returns the local path of the verified file; raises RuntimeError on failure.
    """
    from huggingface_hub import hf_hub_download

    expected_size = GGUF_HF_EXPECTED_SIZE if filename == GGUF_HF_FILENAME else None
    target = os.path.join(model_path, filename)
    os.makedirs(model_path, exist_ok=True)

    # An existing file is only reused if it passes verification; otherwise
    # a previously corrupt/finished download would be trusted forever.
    if os.path.exists(target):
        ok, reason = verify_gguf_file(target, expected_size)
        if ok:
            print(f"✅ GGUF already present and verified ({os.path.getsize(target)} bytes): {target}")
            return target
        print(f"⚠️ Existing GGUF failed verification ({reason}) — removing and re-downloading")
        try:
            os.remove(target)
        except OSError:
            pass

    last_error = None
    for attempt in range(1, GGUF_DOWNLOAD_RETRIES + 1):
        try:
            print(f"⬇️ Downloading {filename} from HuggingFace ({GGUF_HF_REPO}) — attempt {attempt}/{GGUF_DOWNLOAD_RETRIES}...")
            local_path = hf_hub_download(
                repo_id=GGUF_HF_REPO,
                filename=filename,
                repo_type="dataset",
                local_dir=model_path,
            )
            ok, reason = verify_gguf_file(local_path, expected_size)
            if ok:
                print(f"✅ Downloaded and verified GGUF ({os.path.getsize(local_path)} bytes): {local_path}")
                return local_path
            last_error = reason
            print(f"⚠️ Downloaded file failed verification: {reason}")
            try:
                os.remove(local_path)  # discard corrupt file so the retry starts clean
            except OSError:
                pass
        except Exception as e:
            last_error = str(e)
            print(f"⚠️ Download attempt {attempt} failed: {e}")

    raise RuntimeError(
        f"Safe download of {filename} failed after {GGUF_DOWNLOAD_RETRIES} attempts.\n"
        f"Last error: {last_error}\n"
        f"Source: https://huggingface.co/datasets/{GGUF_HF_REPO}/blob/main/{filename}\n"
        f"You can also download it manually and place it in: {model_path}"
    )


class FlashVSR_GGUF_Loader:
    """
    ComfyUI node for loading FlashVSR models from GGUF format.
    
    Automatically handles 5D tensors that were flattened during GGUF conversion,
    reshaping them back to their original dimensions using metadata stored in the file.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        """Define input parameters for the ComfyUI node."""
        # FlashVSR model options
        model_options = ["FlashVSR", "FlashVSR-v1.1"]
        
        # Get list of GGUF files from FlashVSR model directories
        gguf_files = []
        seen_files = set()
        try:
            # Look in both FlashVSR and FlashVSR-v1.1 directories
            for model_name in model_options:
                model_path = os.path.join(folder_paths.models_dir, model_name)
                if os.path.exists(model_path):
                    for file in os.listdir(model_path):
                        if file.endswith(".gguf") and file not in seen_files:
                            gguf_files.append(file)
                            seen_files.add(file)
        except (OSError, AttributeError):
            pass
        
        if not gguf_files:
            # Nothing local yet — offer the auto-downloadable GGUF from HuggingFace
            gguf_files = [GGUF_HF_FILENAME]
        elif GGUF_HF_FILENAME not in gguf_files:
            gguf_files.append(GGUF_HF_FILENAME)
        
        return {
            "required": {
                "model_name": (model_options, {
                    "default": "FlashVSR-v1.1"
                }),
                "gguf_file": (gguf_files, {
                    "default": gguf_files[0] if gguf_files else "No GGUF files found"
                }),
                "torch_dtype": (["auto", "float32", "float16", "bfloat16"], {
                    "default": "auto"
                }),
            }
        }
    
    RETURN_TYPES = ("MODEL_MANAGER",)
    RETURN_NAMES = ("model_manager",)
    FUNCTION = "load_gguf_model"
    CATEGORY = "FlashVSR"
    DESCRIPTION = "Load FlashVSR models from GGUF format with automatic 5D tensor reshaping"
    
    def load_gguf_model(self, model_name, gguf_file, torch_dtype="auto"):
        """
        Load a GGUF model file and create a ModelManager with the loaded models.
        
        Args:
            model_name: FlashVSR model directory name (FlashVSR or FlashVSR-v1.1)
            gguf_file: Name of the GGUF file to load
            torch_dtype: Target dtype for tensors (auto, float32, float16, bfloat16)
            
        Returns:
            Tuple containing the ModelManager with loaded models
        """
        print(f"\n{'='*60}")
        print(f"🚀 FlashVSR GGUF Engine Active: Loading {gguf_file}")
        print(f"{'='*60}")
        
        # Construct path to GGUF file in FlashVSR model directory
        model_path = os.path.join(folder_paths.models_dir, model_name)
        file_path = os.path.join(model_path, gguf_file)
        
        # Check if file exists
        if not os.path.exists(file_path):
            # Fall back to checking other model directories
            alternate_models = ["FlashVSR", "FlashVSR-v1.1"]
            found_alternate = False
            for alt_model in alternate_models:
                if alt_model != model_name:
                    alt_path = os.path.join(folder_paths.models_dir, alt_model, gguf_file)
                    if os.path.exists(alt_path):
                        file_path = alt_path
                        print(f"⚠️ Found GGUF file in {alt_model} instead of {model_name}")
                        found_alternate = True
                        break
            if not found_alternate:
                # Last resort: auto-download the known GGUF from the user's HuggingFace repo
                if gguf_file == GGUF_HF_FILENAME:
                    try:
                        file_path = download_gguf_from_hf(model_path, gguf_file)
                    except Exception as e:
                        raise FileNotFoundError(
                            f"GGUF file not found locally and auto-download failed: {gguf_file}\n"
                            f"Expected location: {os.path.join(model_path, gguf_file)}\n"
                            f"HuggingFace source: {GGUF_HF_REPO} (dataset repo)\n"
                            f"Download error: {e}"
                        )
                else:
                    raise FileNotFoundError(
                        f"GGUF file not found: {gguf_file}\n"
                        f"Expected location: {file_path}\n"
                        f"Please place GGUF files in: {model_path}\n"
                        f"(auto-download is only available for {GGUF_HF_FILENAME} from {GGUF_HF_REPO})"
                    )
        
        print(f"📂 Model directory: {model_path}")
        print(f"📄 Loading GGUF file: {file_path}")
        
        # Determine torch dtype
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "auto": torch.float16,  # Default to float16 for memory efficiency
        }
        
        target_dtype = dtype_map.get(torch_dtype, torch.float16)
        print(f"Target dtype: {target_dtype}")
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Target device: {device}")
        
        # Load state dict from GGUF
        try:
            state_dict = load_state_dict(file_path, torch_dtype=target_dtype)
            print(f"Successfully loaded {len(state_dict)} tensors from GGUF file")
            
            # Log any 5D tensors that were reshaped
            reshaped_count = 0
            for name, tensor in state_dict.items():
                if len(tensor.shape) == 5:
                    reshaped_count += 1
                    print(f"  5D tensor: {name} -> {tensor.shape}")
            
            if reshaped_count > 0:
                print(f"Total 5D tensors reshaped: {reshaped_count}")
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load GGUF file: {file_path}\n"
                f"Error: {str(e)}"
            )
        
        # Create ModelManager and load the model
        try:
            model_manager = ModelManager(
                torch_dtype=target_dtype,
                device=device,
                file_path_list=[]
            )
            
            # Load the model using the state dict
            model_manager.load_model(file_path, device=device, torch_dtype=target_dtype)
            
            print(f"Model loaded successfully")
            print(f"Loaded models: {model_manager.model_name}")
            print(f"{'='*60}\n")
            
            return (model_manager,)
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to create model from GGUF state dict\n"
                f"Error: {str(e)}\n"
                f"Make sure the GGUF file contains a valid FlashVSR model"
            )


# ComfyUI node registration mapping
NODE_CLASS_MAPPINGS = {
    "FlashVSR_GGUF_Loader": FlashVSR_GGUF_Loader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlashVSR_GGUF_Loader": "FlashVSR GGUF Loader",
}
