import torch
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
import os
import json
from tqdm import tqdm
import argparse
import logging
from itertools import islice

# --- 1. SETUP LOGGING ---
# Using the logging module is better for tracking experiments
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_arguments():
    """Parse command-line arguments for reusability."""
    parser = argparse.ArgumentParser(description="Generate image captions using a VLM.")
    
    # --- 2. ADD COMMAND-LINE ARGUMENTS ---
    parser.add_argument("--model_id", type=str, default="llava-hf/llava-v1.6-mistral-7b-hf",
                        help="The Hugging Face model ID to use.")
    parser.add_argument("--dataset_dir", type=str, default=os.path.abspath('../datasets/NYUDepthv2'),
                        help="Path to the root of the dataset directory.")
    parser.add_argument("--input_file", type=str, default="test.txt",
                        help="Name of the file within dataset_dir containing the list of images (e.g., test.txt).")
    parser.add_argument("--output_file", type=str, default="generated_rgb_descriptions.json",
                        help="Name of the output JSON file to save descriptions.")
    parser.add_argument("--prompt", type=str, 
                        default="USER: <image>\nWrite a strictly factual description of the image, focus on spatial relations and object positions.\nASSISTANT:",
                        help="The prompt to use for the VLM.")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Number of images to process in a single batch.")
    parser.add_argument("--max_new_tokens", type=int, default=300,
                        help="Maximum number of new tokens to generate for the description.")
    
    return parser.parse_args()

def load_model_and_processor(model_id):
    """Loads the VLM and its processor with 4-bit quantization."""
    logging.info(f"Loading model: {model_id}")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4"
    )
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
        device_map="auto" # More robust than specifying the device
    )
    processor = AutoProcessor.from_pretrained(model_id)
    logging.info("Model and processor loaded successfully.")
    return model, processor

def batched(iterable, n):
    """Helper function to yield batches of size n from an iterable."""
    it = iter(iterable)
    while True:
        chunk = tuple(islice(it, n))
        if not chunk:
            return
        yield chunk

def main():
    args = parse_arguments()
    
    model, processor = load_model_and_processor(args.model_id)
    
    # Construct full paths
    training_file_path = os.path.join(args.dataset_dir, args.input_file)
    output_file_path = os.path.join(args.dataset_dir, args.output_file)

    try:
        with open(training_file_path, 'r') as f:
            rgb_files_relative = [line.strip().split()[0] for line in f if line.strip()]
        logging.info(f"Found {len(rgb_files_relative)} image paths in {training_file_path}")
    except FileNotFoundError:
        logging.error(f"Error: The input file was not found at {training_file_path}")
        return

    all_descriptions = []
    if os.path.exists(output_file_path):
        with open(output_file_path, 'r') as f:
            all_descriptions = json.load(f)
        logging.info(f"Resumed from existing file with {len(all_descriptions)} entries.")

    processed_rgb_paths = {entry['rgb_path'] for entry in all_descriptions}

    # Filter out already processed files before starting the loop
    files_to_process = [
        rel_path for rel_path in rgb_files_relative 
        if os.path.join(args.dataset_dir, rel_path) not in processed_rgb_paths
    ]
    logging.info(f"{len(files_to_process)} new images to process.")

    try:
        # --- 3. BATCH PROCESSING LOOP ---
        for batch in tqdm(batched(files_to_process, args.batch_size), 
                          total=-(len(files_to_process) // -args.batch_size), # Calculate total number of batches
                          desc="Generating Descriptions"):
            
            image_batch = []
            path_batch = []
            
            for relative_rgb_path in batch:
                full_rgb_path = os.path.join(args.dataset_dir, relative_rgb_path)
                if os.path.exists(full_rgb_path):
                    image_batch.append(Image.open(full_rgb_path).convert("RGB"))
                    path_batch.append(full_rgb_path)
                else:
                    logging.warning(f"Skipping, image not found at: {full_rgb_path}")

            if not image_batch:
                continue

            try:
                inputs = processor(text=[args.prompt] * len(image_batch), images=image_batch, return_tensors="pt", padding=True)
                inputs = inputs.to(model.device)

                output = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                generated_texts = processor.batch_decode(output, skip_special_tokens=True)

                for i, generated_text in enumerate(generated_texts):
                    description = generated_text.split("ASSISTANT:")[1].strip()
                    all_descriptions.append({
                        "rgb_path": path_batch[i],
                        "description": description
                    })
            except Exception as e:
                logging.error(f"Error processing batch. First image in batch: {path_batch[0]}. Error: {e}")

    except KeyboardInterrupt:
        logging.warning("\nProcess interrupted by user. Saving progress...")

    finally:
        with open(output_file_path, 'w') as f:
            json.dump(all_descriptions, f, indent=4)
        logging.info(f"\nProcessing complete. {len(all_descriptions)} descriptions saved to {output_file_path}")

if __name__ == "__main__":
    main()