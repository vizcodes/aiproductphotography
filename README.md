# 📸 AI Product Photoshoot Studio

A Streamlit application that transforms amateur product photos into studio-quality images using AI. Upload your product images, fine-tune an SDXL model with LoRA, and generate professional product photoshoots with automatic 4K upscaling.

## ✨ Features

- **Automated Image Preprocessing**: Background removal and resizing to 1024x1024
- **AI-Powered Captioning**: Automatic image captioning using BLIP
- **LoRA Fine-Tuning**: Fine-tune Stable Diffusion XL on your specific product
- **ControlNet Integration**: Maintain product pose and shape using Canny edge detection
- **Automatic 4K Upscaling**: Generate high-resolution product photos
- **User-Friendly Interface**: Simple Streamlit UI for the entire pipeline

## 🚀 Quick Start

### Prerequisites

- Python 3.13
- NVIDIA GPU with CUDA support (recommended)
- Hugging Face account and token

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd product_photo
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## 📖 Usage

### 1. Configuration

In the sidebar, configure:
- **Hugging Face Token**: Your HF token for model downloads
- **Unique Identifier**: A unique token (e.g., `[V]`) to represent your specific product
- **Product Category**: General description (e.g., "wireless headphones")

### 2. Training

1. Navigate to the **Train Model** tab
2. Upload 3-5 product images (PNG/JPG)
3. Click **Start Training Pipeline**
4. Wait for preprocessing, captioning, and model training to complete

### 3. Generation

1. Navigate to the **Studio (Generate)** tab
2. Enter your prompt (e.g., "a photo of [V] wireless headphones on a wooden table")
3. Select a reference image for pose guidance
4. Click **Generate & Upscale**
5. Download your 4K product photo

## 🏗️ Architecture

### Pipeline Stages

1. **Data Preprocessing**
   - Background removal using `rembg`
   - Image resizing to 1024x1024
   - PNG format conversion

2. **Captioning**
   - BLIP-based automatic captioning
   - Custom prompt prefix with unique identifier
   - Metadata generation in JSONL format

3. **Model Training**
   - SDXL base model fine-tuning
   - LoRA (Low-Rank Adaptation) for efficient training
   - FP16 mixed precision
   - 500 training steps

4. **Image Generation**
   - SDXL with ControlNet (Canny)
   - LoRA weights loading
   - Pose-guided generation

5. **Upscaling**
   - Stable Diffusion x4 Upscaler
   - 4K output resolution
   - Memory-optimized inference

## 📁 Project Structure

```
product_photo/
├── app.py                      # Main Streamlit application
├── utils.py                    # Backend utilities (preprocessing, training, generation)
├── requirements.txt            # Python dependencies
├── processed_images/           # Preprocessed images and metadata
├── product_lora_weights/       # Trained LoRA weights
├── output_images/              # Generated 4K images
└── training.log               # Training logs
```

## 🛠️ Technical Details

### Models Used

- **Base Model**: Stable Diffusion XL 1.0
- **VAE**: SDXL VAE FP16 Fix
- **ControlNet**: Canny SDXL 1.0
- **Captioning**: BLIP Image Captioning Base
- **Upscaler**: Stable Diffusion x4 Upscaler

### Training Parameters

- Resolution: 1024x1024
- Batch Size: 1
- Gradient Accumulation: 4 steps
- Learning Rate: 1e-4
- Max Steps: 500
- Mixed Precision: FP16
- Optimizer: 8-bit Adam

## 🔧 Troubleshooting

### CUDA Not Available

Ensure you have:
- NVIDIA GPU drivers installed
- PyTorch with CUDA support: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`

### Out of Memory Errors

- Reduce batch size in `utils.py`
- Enable gradient checkpointing (already enabled)
- Use CPU offloading for upscaling (already enabled)

### Training Fails

- Check `training.log` for detailed error messages
- Ensure Hugging Face token has write permissions
- Verify at least 3 images are uploaded

## 📝 License

This project is provided as-is for educational and commercial use.

## 🙏 Acknowledgments

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers)
- [Stability AI](https://stability.ai/)
- [Streamlit](https://streamlit.io/)
- [rembg](https://github.com/danielgatis/rembg)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Contact

For questions or support, please open an issue on GitHub.
