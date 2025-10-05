import torch
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig
from PIL import Image
import os
import json
from tqdm import tqdm
import argparse
import logging
from itertools import islice

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_arguments():
    """Parse command-line arguments to make the script configurable."""
    parser = argparse.ArgumentParser(description="Generate image captions using LLaVA-Next.")
    
    # Argument for the model ID from Hugging Face
    parser.add_argument("--model_id", type=str, default="llava-hf/llava-v1.6-mistral-7b-hf",
                        help="The Hugging Face model ID for LLaVA-Next.")
    # Argument for the root directory of the dataset
    parser.add_argument("--dataset_dir", type=str, default=os.path.abspath('../datasets/NYUDepthv2'),
                        help="Path to the root of the dataset directory.")
    # Argument to specify one or more input files (e.g., train.txt, test.txt)
    parser.add_argument("--input_files", nargs='+', default=['train.txt', 'test.txt'],
                        help="One or more input files. Defaults to ['train.txt', 'test.txt'].")
    # Argument for the output JSON file name
    parser.add_argument("--output_file", type=str, default="generated_rgb_descriptions_llava-next.json",
                        help="Name of the output JSON file to save descriptions.")
    # Argument for the VLM prompt
    parser.add_argument("--prompt", type=str, 
                        default="USER: <image>\nWrite a strictly factual description of the image, focusing on object positions and spatial relations.\nASSISTANT:",
                        help="The prompt to use for the VLM.")
    # Argument to control the number of images processed at once
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Number of images to process in a single batch.")
    # Argument to control the maximum length of the generated caption
    parser.add_argument("--max_new_tokens", type=int, default=300,
                        help="Maximum number of new tokens to generate.")
    # Flag to enable 4-bit quantization for memory saving
    parser.add_argument("--quantize", action='store_true',
                        help="Enable 4-bit quantization to save VRAM.")
    
    return parser.parse_args()

def load_model_and_processor(model_id, quantize=False):
    """Loads the LLaVA-Next model and its processor, with optional quantization."""
    logging.info(f"Loading model: {model_id} (Quantization: {quantize})")
    
    # Configure 4-bit quantization if enabled
    quantization_config = None
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4"
        )

    # Load the main VLM from Hugging Face
    model = LlavaNextForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
        device_map="auto"
    ).eval()

    # Load the associated processor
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
    # Parse command-line arguments
    args = parse_arguments()
    # Load the model and processor based on the arguments
    model, processor = load_model_and_processor(args.model_id, args.quantize)
    # Define the full path for the output file
    output_file_path = os.path.join(args.dataset_dir, args.output_file)

    # Read all image paths from the provided input files (e.g., train.txt, test.txt)
    all_relative_paths = []
    for file_name in args.input_files:
        try:
            file_path = os.path.join(args.dataset_dir, file_name)
            with open(file_path, 'r') as f:
                paths = [line.strip().split()[0] for line in f if line.strip()]
                all_relative_paths.extend(paths)
                logging.info(f"Read {len(paths)} image paths from {file_name}")
        except FileNotFoundError:
            logging.error(f"Error: The input file was not found at {file_path}")
    
    # Remove any duplicate paths that might exist between the files
    all_relative_paths = sorted(list(set(all_relative_paths)))
    logging.info(f"Found a total of {len(all_relative_paths)} unique image paths to process.")

    # Load existing descriptions from the output file to allow resuming
    all_descriptions = []
    if os.path.exists(output_file_path):
        with open(output_file_path, 'r') as f:
            all_descriptions = json.load(f)
        logging.info(f"Resumed from existing file with {len(all_descriptions)} entries.")

    # Create a set of already processed paths for quick lookups
    processed_rgb_paths = {entry['rgb_path'] for entry in all_descriptions}
    # Filter the main list to only include paths that haven't been processed yet
    files_to_process = [
        rel_path for rel_path in all_relative_paths
        if rel_path not in processed_rgb_paths
    ]
    logging.info(f"{len(files_to_process)} new images to process.")

    try:
        # Start the main batch processing loop with a progress bar
        for batch in tqdm(batched(files_to_process, args.batch_size), 
                          total=-(len(files_to_process) // -args.batch_size),
                          desc="Generating Descriptions with LLaVA-Next"):
            
            # Prepare lists for the current batch's images and paths
            image_batch, path_batch = [], []
            for relative_rgb_path in batch:
                # Construct the full, absolute path to open the image file
                full_rgb_path = os.path.join(args.dataset_dir, relative_rgb_path)
                if os.path.exists(full_rgb_path):
                    image_batch.append(Image.open(full_rgb_path).convert("RGB"))
                    # Store the relative path for saving in the JSON
                    path_batch.append(relative_rgb_path)
                else:
                    logging.warning(f"Skipping, image not found at: {full_rgb_path}")

            if not image_batch:
                continue

            try:
                # Prepare model inputs for the entire batch
                prompt_batch = [args.prompt] * len(image_batch)
                inputs = processor(
                    text=prompt_batch, 
                    images=image_batch, 
                    return_tensors="pt", 
                    padding=True
                ).to(model.device)

                # Generate descriptions for the batch
                with torch.no_grad():
                    outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
                
                # Decode the generated tokens back into text
                decoded_texts = processor.batch_decode(outputs, skip_special_tokens=True)

                # Process and save each description from the batch
                for i, full_text in enumerate(decoded_texts):
                    # Clean up the output to get only the assistant's response
                    description = full_text.split("ASSISTANT:")[1].strip()
                    # Append the relative path and the final description
                    all_descriptions.append({
                        "rgb_path": path_batch[i],
                        "description": description
                    })

            except Exception as e:
                logging.error(f"Error processing batch. First image in batch: {path_batch[0]}. Error: {e}")

    except KeyboardInterrupt:
        logging.warning("\nProcess interrupted by user. Saving progress...")

    finally:
        # Save all collected descriptions to the final JSON file
        with open(output_file_path, 'w') as f:
            json.dump(all_descriptions, f, indent=4)
        logging.info(f"\nProcessing complete. {len(all_descriptions)} descriptions saved to {output_file_path}")

if __name__ == "__main__":
    main()