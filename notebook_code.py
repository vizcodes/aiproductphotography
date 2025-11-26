!pip install -q rembg peft transformers accelerate torch torchvision opencv-python Pillow xformers bitsandbytes onnxruntime-gpu piq

!wget https://raw.githubusercontent.com/huggingface/diffusers/main/examples/dreambooth/train_dreambooth_lora_sdxl.py

!pip install git+https://github.com/huggingface/diffusers.git

!pip install datasets -q

!accelerate config default





# Standard Library & Colab

import gc

import locale

import os

from glob import glob

from google.colab import drive



# Data, Image Processing & Utilities

import cv2

import numpy as np

import requests

from PIL import Image

from rembg import remove



# Deep Learning Frameworks

import torch

from transformers import CLIPProcessor, CLIPModel

from torchvision import transforms





# Hugging Face Ecosystem (Hub, Datasets, Transformers)

from huggingface_hub import HfApi, notebook_login

from datasets import load_dataset

from transformers import AutoProcessor, BlipForConditionalGeneration



# Diffusers

from diffusers.utils import load_image

from diffusers import (

    AutoencoderKL,

    ControlNetModel,

    DiffusionPipeline,

    StableDiffusionUpscalePipeline,

    StableDiffusionXLControlNetPipeline,

)



from train_dreambooth_lora_sdxl import save_model_card

from huggingface_hub import upload_folder, create_repo

from huggingface_hub import whoami

from pathlib import Path



locale.getpreferredencoding = lambda: "UTF-8"



drive.mount('/content/drive')
notebook_login()
# Create directories

os.makedirs("/content/drive/MyDrive/product_images", exist_ok=True)

os.makedirs("./processed_images", exist_ok=True)



def preprocess_images(input_dir="/content/drive/MyDrive/product_images", output_dir="processed_images", target_size=(1024, 1024)):

    image_paths = glob(os.path.join(input_dir, "*"))

    if not image_paths:

        print(f"No images found in {input_dir}. Please upload some images.")

        return



    print(f"Processing {len(image_paths)} images...")

    for img_path in image_paths:

        try:

            # Load image

            img = Image.open(img_path).convert("RGBA")



            # Remove background

            img_nobg = remove(img)



            # Create white background (optional, or keep transparent for training if supported,

            # but usually SD training prefers RGB. Let's composite on white or neutral gray for 'studio' look if needed,

            # but for 'transparent PNGs' requirement we keep RGBA.

            # However, SDXL training usually expects RGB. Let's normalize to RGB with white bg for training stability.)

            # The prompt says "create transparent PNGs". We will save those.



            # Resize

            img_resized = img_nobg.resize(target_size, Image.LANCZOS)



            # Save

            basename = os.path.basename(img_path)

            name, ext = os.path.splitext(basename)

            save_path = os.path.join(output_dir, f"{name}.png")

            img_resized.save(save_path)

            print(f"Saved processed image to {save_path}")



        except Exception as e:

            print(f"Failed to process {img_path}: {e}")



# Example usage (Uncomment to run after uploading images to 'input_images')

preprocess_images()


device = "cuda" if torch.cuda.is_available() else "cpu"



# load the processor and the captioning model

blip_processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")

blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base",torch_dtype=torch.float16).to(device)



# captioning utility

def caption_images(input_image):

    inputs = blip_processor(images=input_image, return_tensors="pt").to(device, torch.float16)

    pixel_values = inputs.pixel_values



    generated_ids = blip_model.generate(pixel_values=pixel_values, max_length=50)

    generated_caption = blip_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return generated_caption





# create a list of (Pil.Image, path) pairs

local_dir = "./processed_images/"

imgs_and_paths = [(path,Image.open(path)) for path in glob.glob(f"{local_dir}*.png")]



print(imgs_and_paths)

import json



caption_prefix = "a photo of [V] wireless headphones with case, " #@param

with open(f'{local_dir}metadata.jsonl', 'w') as outfile:

  for img in imgs_and_paths:

      caption = caption_prefix + caption_images(img[1]).split("\n")[0]

      print(caption)

      entry = {"file_name":img[0].split("/")[-1], "prompt": caption}

      json.dump(entry, outfile)

      outfile.write('\n')



outfile.close()

# delete the BLIP pipelines and free up some memory

del blip_processor, blip_model

gc.collect()

torch.cuda.empty_cache()
# Set the path to your main dataset folder (e.g., 'my_dataset_folder')

local_dataset_path = "./processed_images"



# Load the dataset using the 'imagefolder' builder

# This will automatically load the train and validation splits if structured as above

dataset = load_dataset("imagefolder", data_dir=local_dataset_path)







# Name for your repository on the Hugging Face Hub

repo_name = "sdxl_boat_headphones"



# Push the dataset to the Hub

dataset.push_to_hub(repo_name)

print(dataset)

#!/usr/bin/env bash

!accelerate launch train_dreambooth_lora_sdxl.py \

  --pretrained_model_name_or_path="stabilityai/stable-diffusion-xl-base-1.0" \

  --pretrained_vae_model_name_or_path="madebyollin/sdxl-vae-fp16-fix" \

  --dataset_name="vizcodes/sdxl_boat_headphones" \

  --output_dir="[V]_wireless_headphones_LORA" \

  --caption_column="prompt"\

  --mixed_precision="fp16" \

  --instance_prompt="a photo of [V] wireless headphones with case" \

  --resolution=1024 \

  --train_batch_size=1 \

  --gradient_accumulation_steps=3 \

  --gradient_checkpointing \

  --learning_rate=1e-4 \

  --snr_gamma=5.0 \

  --lr_scheduler="constant" \

  --lr_warmup_steps=0 \

  --mixed_precision="fp16" \

  --use_8bit_adam \

  --max_train_steps=500 \

  --checkpointing_steps=717 \

  --seed="0"
username = 'vizcodes'

#@markdown make sure the `output_dir` you specify here is the same as the one used for training

output_dir = "[V]_wireless_headphones_LORA" #@param

username = whoami(token=Path("/root/.cache/huggingface/"))["name"]

repo_id = f"{username}/wireless_headphones_LORA"





print(repo_id)



repo_id = create_repo(repo_id, exist_ok=True).repo_id



# change the params below according to your training arguments

save_model_card(

    repo_id = repo_id,

    images=[],

    base_model="stabilityai/stable-diffusion-xl-base-1.0",

    train_text_encoder=False,

    instance_prompt="a photo of [V] wireless headphones with case",

    validation_prompt=None,

    repo_folder=output_dir,

    vae_path="madebyollin/sdxl-vae-fp16-fix",

    use_dora = False

)



upload_folder(

    repo_id=repo_id,

    folder_path=output_dir,

    commit_message="End of training",

    ignore_patterns=["step_*", "epoch_*"],

)
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)

pipe = DiffusionPipeline.from_pretrained(

    "stabilityai/stable-diffusion-xl-base-1.0",

    vae=vae,

    torch_dtype=torch.float16,

    variant="fp16",

    use_safetensors=True

)

pipe.load_lora_weights(repo_id)

_ = pipe.to("cuda")
prompt = "a photo of [V] wireless earphones with case, on a studio lighting one side lighting background" # @param



image = pipe(prompt=prompt, num_inference_steps=50).images[0]

image
prompt = "a photo of [V] wireless headphones with case, in grand canyon background"

negative_prompt = 'low quality, bad quality, sketches'



image = load_image("./processed_images/IMG_20251004_115200494.png")



controlnet_conditioning_scale = 0.5  # recommended for good generalization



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



pipe.load_lora_weights(repo_id)

_ = pipe.to("cuda")



image = np.array(image)

image = cv2.Canny(image, 100, 200)

image = image[:, :, None]

image = np.concatenate([image, image, image], axis=2)

image = Image.fromarray(image)



images = pipe(

    prompt, negative_prompt=negative_prompt, image=image, controlnet_conditioning_scale=controlnet_conditioning_scale,

    num_inference_steps=50).images



images[0].save(f"hug_lab.png")

images[0]
def flush():

    gc.collect()

    torch.cuda.empty_cache()

flush()



del pipe





# 1. MEMORY NUKE (Just to be safe)

gc.collect()

torch.cuda.empty_cache()



# 2. Load the pipeline in Float16 (Saves VRAM)

model_id = "stabilityai/stable-diffusion-x4-upscaler"

pipeline = StableDiffusionUpscalePipeline.from_pretrained(

    model_id,

    torch_dtype=torch.float16

)



# 3. THE CRITICAL FIX: Cast VAE to Float32

# This solves "expected scalar type Half but found Float" without exploding memory

pipeline.vae = pipeline.vae.to(dtype=torch.float32)



# 4. MAXIMUM MEMORY SAVING SETTINGS

# Sequential offload is slower but allows running 4k upscale on much smaller GPUs

pipeline.enable_sequential_cpu_offload()

pipeline.enable_vae_tiling()          # Splits image into tiles

pipeline.enable_attention_slicing()   # Slices attention computation



# 5. Run Inference

# Note: We do NOT use .to("cuda") manually. The offloader handles it.

try:

    print("Processing...")

    low_res_img = Image.open("/content/hug_lab.png").convert("RGB")



    # We pass the prompt. The pipeline handles the mixed precision (fp16 unet + fp32 vae)

    upscaled_image = pipeline(

        prompt="high quality studio product photo",

        image=low_res_img

    ).images[0]



    upscaled_image.save("final_output_4k.png")

    upscaled_image

    print("✅ Success! Image saved.")



except Exception as e:

    print(f"❌ Error: {e}")
upscaled_image


import torch

import piq

from PIL import Image

from transformers import CLIPProcessor, CLIPModel

from torchvision import transforms

# --- 1. Setup & Configuration ---

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")



# Load CLIP model for Identity metric

# We use the standard OpenAI CLIP model

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")









# --- 1. Setup & Configuration ---

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")



# Load CLIP model for Identity metric

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)

clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")



# Define paths (REPLACE THESE WITH YOUR ACTUAL FILENAMES)

path_to_original = "./processed_images/IMG_20251004_115200494.png"  # The clean reference image

path_to_generated = './final_output_4k.png'# Your final output



# --- 2. Calculate CLIP-I (Identity Preservation) ---

print("📊 Calculating CLIP-I Score...")



original_image = Image.open(path_to_original).convert("RGB")

generated_image = Image.open(path_to_generated).convert("RGB")



inputs = clip_processor(images=[original_image, generated_image], return_tensors="pt", padding=True)

pixel_values = inputs['pixel_values'].to(device)



with torch.no_grad():

    image_features = clip_model.get_image_features(pixel_values)



# Normalize and calculate cosine similarity

image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)

clip_score = (image_features[0] @ image_features[1]).item()



# --- 3. Calculate BRISQUE (Natural Image Quality) ---

print("📊 Calculating BRISQUE Score...")



# Prepare image for BRISQUE

# Convert to tensor, add batch dimension, and ensure it's on the GPU

to_tensor = transforms.ToTensor()

gen_tensor = to_tensor(generated_image).unsqueeze(0).to(device)



# Calculate BRISQUE score using the piq library

# Note: BRISQUE expects inputs in range [0, 1], which ToTensor provides.

brisque_score = piq.brisque(gen_tensor, data_range=1.0, reduction='none').item()



# --- 4. Print Final Results ---

print("\n" + "="*30)

print(f"🔹 CLIP-I Score (Identity): {clip_score:.4f}")

print("   (Higher is better. >0.40 is excellent)")

print("-" * 30)

print(f"🔹 BRISQUE Score (Quality): {brisque_score:.4f}")

print("   (Lower is better. <30 is excellent)")

print("="*30 + "\n")