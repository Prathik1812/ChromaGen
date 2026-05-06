import os
import json
import time
import requests
import io
from tqdm import tqdm
from PIL import Image
import torch
import numpy as np
from dotenv import load_dotenv
from huggingface_hub import login

# Import ChromaGen modules
try:
    from modules.color_extraction import extract_palette
    from modules.palette_analysis import analyze_palette
    from modules.prompt_builder import build_generation_prompt
    from modules.pfs_metric import compute_pfs, plot_pfs_comparison
    from modules.color_correction import correct_with_pfs_loop
except ImportError:
    # Fallback for direct execution or different structure
    try:
        from color_extraction import extract_palette
        from palette_analysis import analyze_palette
        from prompt_builder import build_generation_prompt
        from pfs_metric import compute_pfs, plot_pfs_comparison
        from color_correction import correct_with_pfs_loop
    except ImportError:
        print("Warning: Some ChromaGen modules could not be imported. Some functions may fail.")

class ModelRegistry:
    """Registry of supported models for image generation."""
    MODELS = {
        "sd-1.5": "runwayml/stable-diffusion-v1-5",
        "sd-2.1": "stabilityai/stable-diffusion-2-1",
        "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
        "flux": "black-forest-labs/FLUX.1-dev",
        "playground": "playgroundai/playground-v2.5-1024px-aesthetic",
        "kandinsky": "ai-forever/kandinsky-3",
        "dalle-3": "openai-api"
    }

# Global cache for loaded models
_MODEL_CACHE = {}

def setup_environment():
    """
    Sets up the environment for generation.
    Loads .env, sets HF_HOME, and logs into HuggingFace.
    Returns a dict of available API keys.
    """
    load_dotenv()
    
    # Set HF_HOME for caching if provided in .env
    hf_home = os.getenv("HF_HOME", os.path.join(os.getcwd(), "models"))
    os.environ["HF_HOME"] = hf_home
    os.makedirs(hf_home, exist_ok=True)
    
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    if hf_token:
        try:
            login(token=hf_token)
            print("Successfully logged into HuggingFace")
        except Exception as e:
            print(f"Failed to log into HuggingFace: {str(e)}")
    
    api_keys = {
        "openai": os.getenv("OPENAI_API_KEY"),
        "hf": hf_token
    }
    
    print("Available Pipelines:")
    if api_keys['hf']:
        print("  - HuggingFace Models: Active (Free)")
    if api_keys['openai']:
        print("  - DALL-E 3: Active (Optional)")
    
    return api_keys

def load_model(model_name, cache_dir=None):
    """
    Loads a model from the registry.
    Handles CUDA vs CPU and memory optimizations.
    """
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]
    
    if model_name not in ModelRegistry.MODELS:
        raise ValueError(f"Model {model_name} not found in registry.")
    
    model_id = ModelRegistry.MODELS[model_name]
    
    if model_id == "openai-api":
        return "openai-api"

    print(f"Loading model: {model_name} ({model_id})")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if device == "cuda" else torch.float32
    
    try:
        from diffusers import AutoPipelineForText2Image
        
        # Determine pipeline type based on model_name
        if "flux" in model_name:
            from diffusers import FluxPipeline
            pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        elif "kandinsky" in model_name:
            from diffusers import KandinskyV3Pipeline
            pipe = KandinskyV3Pipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        elif "sdxl" in model_name or "playground" in model_name:
            from diffusers import StableDiffusionXLPipeline
            pipe = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch_dtype, variant="fp16" if device == "cuda" else None)
        else:
            from diffusers import StableDiffusionPipeline
            pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        
        if device == "cuda":
            # Enable memory optimizations
            try:
                pipe.enable_model_cpu_offload()
                print("  Memory optimization: Model CPU offload enabled")
            except:
                pipe = pipe.to(device)
                print(f"  Model moved to {device}")
        else:
            print("  Running on CPU (this may be slow)")
            
        _MODEL_CACHE[model_name] = pipe
        print(f"Successfully loaded {model_name}")
        return pipe
        
    except Exception as e:
        print(f"Error loading model {model_name}: {str(e)}")
        return None

def generate_with_model(model_name="sd-1.5", prompt_dict=None, output_dir="experiments"):
    """
    Generates an image using any model in the registry.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{model_name}_output.png")
    
    if model_name == "dalle-3":
        return generate_with_dalle(prompt_dict, output_dir=output_dir)
    
    try:
        pipe = load_model(model_name)
        if pipe is None:
            raise ValueError(f"Failed to load pipeline for {model_name}")
        
        positive = prompt_dict.get("positive", "")
        negative = prompt_dict.get("negative", "")
        
        print(f"Generating image with {model_name}...")
        start_time = time.time()
        
        # Generation call varies slightly by pipeline but most follow this pattern
        result = pipe(
            prompt=positive,
            negative_prompt=negative,
            num_inference_steps=30,
            guidance_scale=7.5
        )
        
        image = result.images[0]
        image.save(output_path)
        gen_time = time.time() - start_time
        
        print(f"Successfully saved generated image to {output_path}")
        
        return {
            "image_path": output_path,
            "model": model_name,
            "prompt_used": positive,
            "generation_time": gen_time,
            "success": True,
            "error": None
        }
        
    except Exception as e:
        print(f"Error in generate_with_model ({model_name}): {str(e)}")
        # Return mock result if requested or as fallback
        return {
            "image_path": None,
            "model": model_name,
            "prompt_used": prompt_dict.get("positive", ""),
            "success": False,
            "error": str(e)
        }

def generate_with_dalle(prompt_dict, output_dir="experiments"):
    """
    Calls OpenAI DALL-E 3 API.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "dalle-3_output.png")
    api_key = os.getenv("OPENAI_API_KEY")
    
    positive = prompt_dict.get("positive", "")
    
    if not api_key:
        # Silently skip as per requirement
        return {
            "image_path": None,
            "model": "dalle-3",
            "prompt_used": positive,
            "success": False,
            "error": "OpenAI API key not found. DALL-E 3 skipped."
        }
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        
        print("Calling DALL-E 3 API...")
        response = client.images.generate(
            model="dall-e-3",
            prompt=positive,
            size="1024x1024",
            quality="hd",
            n=1,
        )
        
        image_url = response.data[0].url
        img_data = requests.get(image_url).content
        img = Image.open(io.BytesIO(img_data))
        img.save(output_path)
        
        return {
            "image_path": output_path,
            "model": "dalle-3",
            "prompt_used": positive,
            "success": True,
            "error": None
        }
    except Exception as e:
        print(f"DALL-E API Error: {str(e)}")
        return {
            "image_path": None,
            "model": "dalle-3",
            "prompt_used": positive,
            "success": False,
            "error": str(e)
        }

def benchmark_all_models(prompt_dict, palette_colors, models_to_test=None):
    """
    Runs generation on all available models and computes PFS.
    """
    if models_to_test is None:
        models_to_test = ["sd-1.5", "sd-2.1", "sdxl", "flux"]
    
    # Filter out DALL-E 3 if no API key is found
    if "dalle-3" in models_to_test and not os.getenv("OPENAI_API_KEY"):
        print("Note: Removing DALL-E 3 from benchmark (OpenAI key missing)")
        models_to_test = [m for m in models_to_test if m != "dalle-3"]
        
    benchmark_results = {}
    
    print(f"Starting benchmark for {len(models_to_test)} models...")
    
    for model in models_to_test:
        print(f"\nBenchmarking {model}...")
        start_time = time.time()
        res = generate_with_model(model, prompt_dict)
        gen_time = time.time() - start_time
        
        if res["success"] and res["image_path"]:
            pfs_data = compute_pfs(palette_colors, res["image_path"])
            benchmark_results[model] = {
                "pfs_score": pfs_data["pfs_score"],
                "image_path": res["image_path"],
                "generation_time": gen_time,
                "success": True
            }
        else:
            benchmark_results[model] = {
                "pfs_score": 0.0,
                "image_path": None,
                "generation_time": gen_time,
                "success": False,
                "error": res.get("error")
            }
            
    # Save benchmark report
    os.makedirs("experiments", exist_ok=True)
    with open("experiments/model_benchmark.json", "w") as f:
        json.dump(benchmark_results, f, indent=4)
        
    # Plot comparison
    plot_pfs_comparison(benchmark_results, output_path="experiments/model_benchmark_plot.png")
    
    return benchmark_results

def generate_3d_shape(object_name, palette_colors, output_dir="experiments"):
    """
    Uses openai/shap-e to generate a 3D mesh.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "output_3d.gif")
    
    try:
        from diffusers import ShapEPipeline
        from diffusers.utils import export_to_gif
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Shap-E on {device}...")
        
        pipe = ShapEPipeline.from_pretrained("openai/shap-e", torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        pipe = pipe.to(device)
        
        # Get dominant color from palette (first color)
        dominant_color = palette_colors[0]
        color_hex = '#%02x%02x%02x' % dominant_color
        
        prompt = f"a 3D model of a {object_name}, colored in {color_hex}"
        print(f"Generating 3D shape: {prompt}")
        
        images = pipe(
            prompt,
            guidance_scale=15.0,
            num_inference_steps=64,
            frame_size=256,
        ).images[0]
        
        export_to_gif(images, output_path)
        print(f"3D output saved to {output_path}")
        return output_path
        
    except Exception as e:
        print(f"Error generating 3D shape: {str(e)}")
        return None

def chromagen_generate(image_path, 
                       object_name, 
                       model="sd-1.5", 
                       use_correction=True, 
                       target_pfs=85.0, 
                       generate_3d=False):
    """
    THE MASTER PIPELINE FUNCTION
    """
    print(f"\n--- ChromaGen Pipeline: {object_name} ---")
    
    # Step 1: Extract Palette
    print("Step 1: Extracting palette...")
    colors, percentages = extract_palette(image_path)
    
    # Step 2: Analyze Palette
    print("Step 2: Analyzing palette...")
    analysis = analyze_palette(colors, percentages)
    
    # Step 3: Build Generation Prompt
    print("Step 3: Building prompt...")
    prompt_dict = build_generation_prompt(object_name, analysis)
    
    # Step 4: Generate Image
    print(f"Step 4: Generating with {model}...")
    gen_res = generate_with_model(model, prompt_dict)
    
    if not gen_res["success"]:
        return {"success": False, "error": gen_res["error"]}
    
    generated_image = gen_res["image_path"]
    
    # Step 5: Compute PFS
    print("Step 5: Computing initial PFS...")
    initial_pfs_data = compute_pfs(colors, generated_image)
    initial_pfs = initial_pfs_data["pfs_score"]
    print(f"Initial PFS: {initial_pfs}")
    
    # Step 6: Correction Loop
    corrected_image = generated_image
    final_pfs = initial_pfs
    if use_correction and initial_pfs < target_pfs:
        print(f"Step 6: Correcting image (Target: {target_pfs})...")
        correction_res = correct_with_pfs_loop(generated_image, colors, target_pfs=target_pfs)
        corrected_image = correction_res["final_image_path"]
        final_pfs = correction_res["final_pfs"]
    else:
        print("Step 6: Skipping correction.")
        
    # Step 7: Final PFS
    print(f"Step 7: Final PFS: {final_pfs}")
    
    # Step 8: 3D Shape
    three_d_output = None
    if generate_3d:
        print("Step 8: Generating 3D shape...")
        three_d_output = generate_3d_shape(object_name, colors)
    
    improvement = final_pfs - initial_pfs
    
    results = {
        "input_image": image_path,
        "object": object_name,
        "palette": [list(c) for c in colors],
        "analysis": analysis,
        "prompt": prompt_dict,
        "generated_image": generated_image,
        "corrected_image": corrected_image,
        "initial_pfs": float(initial_pfs),
        "final_pfs": float(final_pfs),
        "improvement": float(round(improvement, 2)),
        "mood": analysis.get("mood", {}).get("overall_mood", "unknown"),
        "palette_name": analysis.get("palette_name", "unknown"),
        "3d_output": three_d_output,
        "success": True
    }
    
    return results

def batch_generate(image_paths, object_names, model="sd-1.5"):
    """
    Runs chromagen_generate for multiple inputs.
    """
    results = []
    print(f"Starting batch generation of {len(image_paths)} items...")
    
    for img, obj in tqdm(zip(image_paths, object_names), total=len(image_paths)):
        try:
            res = chromagen_generate(img, obj, model=model)
            results.append(res)
        except Exception as e:
            print(f"Error in batch item: {str(e)}")
            
    save_results_report(results, "experiments/batch_report.json")
    return results

def save_results_report(results, output_path="experiments/report.json"):
    """
    Saves results as formatted JSON.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NpEncoder, self).default(obj)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4, cls=NpEncoder)
    
    print(f"Results saved to {output_path}")
    return output_path

# .env Template:
# HUGGINGFACE_TOKEN=your_token_here
# OPENAI_API_KEY=your_key_here
# HF_HOME=./models

def mock_test():
    """
    Mock test function that runs entire pipeline with dummy data.
    """
    print("\n--- Running ChromaGen MOCK TEST ---")
    setup_environment()
    
    # Create dummy image
    os.makedirs("experiments", exist_ok=True)
    dummy_input = "experiments/input_test.png"
    img = Image.new('RGB', (100, 100), (255, 0, 0))
    img.save(dummy_input)
    
    # Run pipeline in mock mode (uses free HuggingFace models)
    try:
        result = chromagen_generate(
            dummy_input, 
            "test object", 
            model="sd-1.5", 
            use_correction=False,
            generate_3d=False
        )
        
        print("\nTest Result Summary:")
        print(f"  Success: {result['success']}")
        print(f"  Initial PFS: {result.get('initial_pfs')}")
        print(f"  Final PFS: {result.get('final_pfs')}")
        
        save_results_report(result)
        print("Mock test completed successfully.")
    except Exception as e:
        print(f"Mock test failed: {str(e)}")

if __name__ == "__main__":
    mock_test()
