import streamlit as st
import os
import time
import subprocess
import glob
from utils import (
    preprocess_images,
    caption_images,
    run_training,
    generate_product_image,
    upscale_image,
    PROCESSED_DIR,
    LORA_OUTPUT_DIR,
    OUTPUT_DIR
)
from PIL import Image

# Page Config
st.set_page_config(
    page_title="AI Product Photoshoot",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern look
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        border-radius: 5px;
        height: 3em;
    }
    .stTextInput>div>div>input {
        border-radius: 5px;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #333;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #555;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">📸 AI Product Photoshoot Studio</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("Configuration")
    hf_token = st.text_input("Hugging Face Token (Write)", type="password", help="Required for downloading models and pushing if configured.")
    concept_token = st.text_input("Unique Identifier", value="[V]", help="A unique 'name' for your specific product. Keep as [V] or use something unique like 'sks'.")
    class_prompt = st.text_input("Product Category", value="wireless headphones with case", help="The general category of your product (e.g. 'smart watch', 'running shoes').")
    
    st.divider()
    st.info("Ensure you have a GPU enabled environment.")

# Tabs
tab_train, tab_studio = st.tabs(["🎓 Train Model", "✨ Studio (Generate)"])

# --- Tab 1: Training ---
with tab_train:
    st.markdown('<div class="sub-header">1. Upload & Train</div>', unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Upload Product Images (3-5 recommended)", 
        type=['png', 'jpg', 'jpeg'], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.image([Image.open(f) for f in uploaded_files], width=150, caption=[f.name for f in uploaded_files])
    
    start_training = st.button("🚀 Start Training Pipeline")
    
    # Session state for training
    if 'training_process' not in st.session_state:
        st.session_state.training_process = None
    if 'training_log' not in st.session_state:
        st.session_state.training_log = "training.log"

    if start_training and uploaded_files:
        if not hf_token:
            st.warning("Please provide a Hugging Face Token in the sidebar.")
        else:
            with st.status("Processing Images...", expanded=True) as status:
                # 1. Preprocess
                st.write("Removing backgrounds and resizing...")
                processed_paths = preprocess_images(uploaded_files)
                
                # 2. Caption
                st.write("Generating captions...")
                caption_images(processed_paths, concept_token, class_prompt)
                
                status.update(label="Preprocessing Complete!", state="complete", expanded=False)
            
            # 3. Train
            st.write("Starting Training... (This may take a while)")
            
            # Open log file
            log_file = open(st.session_state.training_log, "w")
            
            # Start process
            process = run_training(hf_token, concept_token, class_prompt)
            st.session_state.training_process = process
            
            # We can't pickle the process object easily to keep it across reruns if we were doing that,
            # but here we are in a script run. 
            # To show logs in real-time, we need a loop.
            
            log_placeholder = st.empty()
            progress_bar = st.progress(0)
            
            while True:
                # Read output
                output = process.stdout.readline()
                if output == '' and process.poll() is not None:
                    break
                if output:
                    # Write to log file
                    log_file.write(output)
                    log_file.flush()
                    
                    # Print to terminal
                    print(output.strip())
                    
                    # Update UI
                    log_placeholder.code(output.strip())
                    
                    # Try to parse progress (very rough)
                    if "Steps:" in output:
                        try:
                            # Example: Steps: 10% 50/500 ...
                            parts = output.split("%")
                            if len(parts) > 1:
                                percent = int(parts[0].split()[-1])
                                progress_bar.progress(percent / 100)
                        except:
                            pass
                            
            rc = process.poll()
            log_file.close()
            
            if rc == 0:
                st.success("Training Completed Successfully! 🎉")
                st.balloons()
            else:
                st.error("Training Failed. Check logs.")

# --- Tab 2: Studio ---
with tab_studio:
    st.markdown('<div class="sub-header">2. Generate Product Photos</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        prompt_input = st.text_area("Prompt", value=f"a photo of {concept_token} wireless headphones with case, on a wooden table, soft lighting, 4k, high quality")
        negative_prompt = st.text_input("Negative Prompt", value="low quality, bad quality, sketches, blurry, ugly")
        
        # Reference image for ControlNet (Canny)
        # Ideally, we pick one of the uploaded images or a specific "pose" image.
        # Let's list processed images if available.
        processed_images = glob.glob(os.path.join(PROCESSED_DIR, "*.png"))
        if processed_images:
            ref_image_path = st.selectbox("Select Reference Image (for pose/shape)", processed_images)
            if ref_image_path:
                st.image(ref_image_path, caption="Reference Pose", width=200)
        else:
            st.warning("No processed images found. Please upload and process images in the Train tab first.")
            ref_image_path = None

        generate_btn = st.button("✨ Generate & Upscale")

    with col2:
        if generate_btn and ref_image_path:
            # Check if LoRA exists
            # The training script output dir might be different depending on how it ran.
            # We set it to LORA_OUTPUT_DIR in utils.
            # But `train_dreambooth_lora_sdxl.py` creates subfolders usually.
            # We'll try to load from LORA_OUTPUT_DIR.
            
            if not os.path.exists(LORA_OUTPUT_DIR) or not os.listdir(LORA_OUTPUT_DIR):
                st.error("LoRA model not found. Please train the model first.")
            else:
                with st.spinner("Generating Image..."):
                    # 1. Generate
                    gen_image = generate_product_image(
                        prompt=prompt_input,
                        negative_prompt=negative_prompt,
                        reference_image_path=ref_image_path,
                        lora_path=LORA_OUTPUT_DIR,
                        concept_token=concept_token
                    )
                    
                    if gen_image:
                        st.subheader("Generated (1024x1024)")
                        st.image(gen_image, use_container_width=True)
                        
                        # 2. Upscale
                        with st.spinner("Upscaling to 4k..."):
                            upscaled_image = upscale_image(gen_image, prompt=prompt_input)
                            
                            st.subheader("Upscaled (4k)")
                            st.image(upscaled_image, use_container_width=True)
                            
                            # Save for download
                            output_path = os.path.join(OUTPUT_DIR, f"generated_{int(time.time())}.png")
                            upscaled_image.save(output_path)
                            
                            with open(output_path, "rb") as file:
                                btn = st.download_button(
                                    label="Download 4k Image",
                                    data=file,
                                    file_name=os.path.basename(output_path),
                                    mime="image/png"
                                )
                    else:
                        st.error("Generation failed.")

