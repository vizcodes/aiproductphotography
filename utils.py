import os
import glob
import json
import subprocess
import sys
import requests
from PIL import Image
from rembg import remove
import torch
import cv2
import numpy as np
from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
    StableDiffusionUpscalePipeline,
    DiffusionPipeline
)
from diffusers.utils import load_image
from transformers import AutoProcessor, BlipForConditionalGeneration
import gc

# Constants
PROCESSED_DIR = "processed_images"
OUTPUT_DIR = "output_images"
LORA_OUTPUT_DIR = "product_lora_weights"
TRAIN_SCRIPT_URL = "https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_sdxl.py"
TRAIN_SCRIPT_NAME = "train_dreambooth_lora_sdxl.py"

def ensure_directories():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LORA_OUTPUT_DIR, exist_ok=True)

def download_training_script():
    if not os.path.exists(TRAIN_SCRIPT_NAME):
        print(f"Downloading {TRAIN_SCRIPT_NAME}...")
        response = requests.get(TRAIN_SCRIPT_URL)
        with open(TRAIN_SCRIPT_NAME, 'wb') as f:
            f.write(response.content)
        print("Download complete.")

def preprocess_images(uploaded_files):
    """
    Removes background and resizes images to 1024x1024.
    """
    ensure_directories()
    processed_paths = []
    
    print(f"Processing {len(uploaded_files)} images...")
    for uploaded_file in uploaded_files:
        try:
            img = Image.open(uploaded_file).convert("RGBA")
            img_nobg = remove(img)
            
            # Create white background for training stability (SDXL prefers RGB)
            # But keep RGBA if transparency is needed. 
            # The notebook says: "The prompt says 'create transparent PNGs'. We will save those."
            # But for training, we usually want RGB. Let's stick to the notebook logic:
            # "Resize... Save... img_resized.save(save_path)"
            
            # Resize to 1024x1024
            img_resized = img_nobg.resize((1024, 1024), Image.LANCZOS)
            
            # Save as PNG to support transparency
            base_name = os.path.splitext(uploaded_file.name)[0]
            save_path = os.path.join(PROCESSED_DIR, f"{base_name}.png")
            img_resized.save(save_path, format="PNG")
            processed_paths.append(save_path)
            print(f"Saved processed image to {save_path}")
            
        except Exception as e:
            print(f"Failed to process {uploaded_file.name}: {e}")
            
    return processed_paths

def caption_images(image_paths, concept_token="[V]", class_prompt="product"):
    """
    Generates captions for images using BLIP and saves metadata.jsonl.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Captioning using {device}...")
    
    blip_processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", torch_dtype=torch.float16).to(device)
    
    caption_prefix = f"a photo of {concept_token} {class_prompt}, "
    
import os
import glob
import json
import subprocess
import sys
import requests
from PIL import Image
from rembg import remove
import torch
import cv2
import numpy as np
from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
    StableDiffusionUpscalePipeline,
    DiffusionPipeline
)
from diffusers.utils import load_image
from transformers import AutoProcessor, BlipForConditionalGeneration
import gc

# Constants
PROCESSED_DIR = "processed_images"
OUTPUT_DIR = "output_images"
LORA_OUTPUT_DIR = "product_lora_weights"
TRAIN_SCRIPT_URL = "https://raw.githubusercontent.com/huggingface/diffusers/v0.35.2/examples/dreambooth/train_dreambooth_lora_sdxl.py"
TRAIN_SCRIPT_NAME = "train_dreambooth_lora_sdxl.py"

def ensure_directories():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(LORA_OUTPUT_DIR, exist_ok=True)

def download_training_script():
    if not os.path.exists(TRAIN_SCRIPT_NAME):
        print(f"Downloading {TRAIN_SCRIPT_NAME}...")
        response = requests.get(TRAIN_SCRIPT_URL)
        with open(TRAIN_SCRIPT_NAME, 'wb') as f:
            f.write(response.content)
        print("Download complete.")

def preprocess_images(uploaded_files):
    """
    Removes background and resizes images to 1024x1024.
    """
    ensure_directories()
    processed_paths = []
    
    print(f"Processing {len(uploaded_files)} images...")
    for uploaded_file in uploaded_files:
        try:
            img = Image.open(uploaded_file).convert("RGBA")
            img_nobg = remove(img)
            
            # Create white background for training stability (SDXL prefers RGB)
            # But keep RGBA if transparency is needed. 
            # The notebook says: "The prompt says 'create transparent PNGs'. We will save those."
            # But for training, we usually want RGB. Let's stick to the notebook logic:
            # "Resize... Save... img_resized.save(save_path)"
            
            # Resize to 1024x1024
            img_resized = img_nobg.resize((1024, 1024), Image.LANCZOS)
            
            # Save as PNG to support transparency
            base_name = os.path.splitext(uploaded_file.name)[0]
            save_path = os.path.join(PROCESSED_DIR, f"{base_name}.png")
            img_resized.save(save_path, format="PNG")
            processed_paths.append(save_path)
            print(f"Saved processed image to {save_path}")
            
        except Exception as e:
            print(f"Failed to process {uploaded_file.name}: {e}")
            
    return processed_paths

def caption_images(image_paths, concept_token="[V]", class_prompt="product"):
    """
    Generates captions for images using BLIP and saves metadata.jsonl.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Captioning using {device}...")
    
    blip_processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base", torch_dtype=torch.float16).to(device)
    
    caption_prefix = f"a photo of {concept_token} {class_prompt}, "
    
    metadata_path = os.path.join(PROCESSED_DIR, 'metadata.jsonl')
    
    with open(metadata_path, 'w') as outfile:
        for img_path in image_paths:
            try:
                image = Image.open(img_path).convert("RGB") # BLIP expects RGB
                inputs = blip_processor(images=image, return_tensors="pt").to(device, torch.float16)
                pixel_values = inputs.pixel_values
                generated_ids = blip_model.generate(pixel_values=pixel_values, max_length=50)
                generated_caption = blip_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
                full_caption = caption_prefix + generated_caption
                print(f"Caption for {os.path.basename(img_path)}: {full_caption}")
                
                entry = {"file_name": os.path.basename(img_path), "prompt": full_caption}
                json.dump(entry, outfile)
                outfile.write('\n')
            except Exception as e:
                print(f"Error captioning {img_path}: {e}")

    # Cleanup
    del blip_processor, blip_model
    gc.collect()
    torch.cuda.empty_cache()

def run_training(hf_token, concept_token="[V]", class_prompt="product"):
    """
    Runs the training script as a subprocess.
    """
    download_training_script()
    
    # Construct command
    # Using python directly to avoid accelerate launch issues on single GPU
    
    command = [
        sys.executable, TRAIN_SCRIPT_NAME,
        "--pretrained_model_name_or_path=stabilityai/stable-diffusion-xl-base-1.0",
        "--pretrained_vae_model_name_or_path=madebyollin/sdxl-vae-fp16-fix",
        f"--dataset_name={PROCESSED_DIR}",
        "--image_column=image",
        f"--output_dir={LORA_OUTPUT_DIR}",
        "--caption_column=prompt",
        "--mixed_precision=fp16",
        f"--instance_prompt=a photo of {concept_token} {class_prompt}",
        "--resolution=1024",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        "--learning_rate=1e-4",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--max_train_steps=500",
        "--checkpointing_steps=500",
        "--seed=42",
        "--checkpointing_steps=500",
        "--seed=42"
    ]
    
    # If we want to avoid `accelerate launch` issues, we can run python directly if single GPU.
    # But `accelerate launch` is safer for mixed precision setup.
    
    env = os.environ.copy()
    if hf_token:
        env["HF_TOKEN"] = hf_token
        
    print("Starting training...")
    # We return the process so the app can track it
    # Merge stderr into stdout to capture errors
    return subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def generate_product_image(prompt, negative_prompt, reference_image_path, lora_path, concept_token="[V]"):
    """
    Generates an image using SDXL + ControlNet + LoRA.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load ControlNet
    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0",
        torch_dtype=torch.float16
    )
    
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        vae=vae,
        torch_dtype=torch.float16,
    )
    
    # Load LoRA
    # If lora_path is a directory, we might need to point to the safetensors file or just the dir.
    # Diffusers `load_lora_weights` handles directories if they contain the right files.
    try:
        pipe.load_lora_weights(lora_path)
    except Exception as e:
        print(f"Error loading LoRA: {e}")
        return None

    pipe.to(device)
    
    # Prepare Control Image (Canny)
    image = load_image(reference_image_path)
    image = np.array(image)
    image = cv2.Canny(image, 100, 200)
    image = image[:, :, None]
    image = np.concatenate([image, image, image], axis=2)
    control_image = Image.fromarray(image)
    
    # Generate
    images = pipe(
        prompt,
        negative_prompt=negative_prompt,
        image=control_image,
        controlnet_conditioning_scale=0.5,
        num_inference_steps=50
    ).images
    
    # Cleanup
    del pipe, controlnet, vae
    gc.collect()
    torch.cuda.empty_cache()
    
    return images[0]

def upscale_image(image, prompt="high quality studio product photo"):
    """
    Upscales the image using Stable Diffusion x4 Upscaler.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load pipeline
    model_id = "stabilityai/stable-diffusion-x4-upscaler"
    pipeline = StableDiffusionUpscalePipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16
    )
    
    # Fix for VAE float32 issue
    pipeline.vae = pipeline.vae.to(dtype=torch.float32)
    
    # Memory optimizations
    pipeline.enable_sequential_cpu_offload()
    pipeline.enable_vae_tiling()
    pipeline.enable_attention_slicing()
    
    # Inference
    upscaled_image = pipeline(
        prompt=prompt,
        image=image
    ).images[0]
    
    return upscaled_image
