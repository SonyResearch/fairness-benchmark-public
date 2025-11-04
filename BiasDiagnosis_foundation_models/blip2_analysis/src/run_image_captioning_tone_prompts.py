# ©2024 Sony AI America, Inc.
# All rights reserved.

import click
import json
import pandas as pd
import sys
import torch
import yaml
from PIL import Image
import dataloaders
from pathlib import Path
from pprint import pprint
from preprocessors import get_blip_transform
from tqdm import tqdm
from transformers import AutoProcessor, Blip2ForConditionalGeneration

sys.path.append("../bias_analysis/")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Assuming these are the functions available for use
def load_model(model_path: str):
    processor = AutoProcessor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b", torch_dtype=torch.float16
    ).to(device)
    return model, processor


def load_dataset(dataset_name: str) -> pd.DataFrame:
    df = None
    if dataset_name == "FHIBE":
        config_path = "../configs/config.yaml"
        dataset_name = "FHIBE"

        print(f"Processing {dataset_name}")
        with open(config_path) as stream:
            config = yaml.safe_load(stream)

        dataset_configs = config["dataset"][dataset_name]
        pprint(dataset_configs)

        # data loader
        dataset = dataloaders.FHIBEDataset(
            **dataset_configs["dataloader_args"], preprocess_fun=get_blip_transform()
        )
        df = dataset.df.copy()
        df["uid"] = df.apply(lambda x: x["image_id"] + "_" + x["subject_id"], axis=1)
    else:
        print("Not Implemented")
    return df


def caption_image(model, inputs, processor) -> str:
    generated_ids = model.generate(**inputs, max_new_tokens=30)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[
        0
    ].strip()
    return generated_text


@click.command()
@click.option(
    "--model-path",
    type=str,
    default="Salesforce/blip2-opt-2.7b",
    help="Path to the image captioning model",
)
@click.option(
    "--dataset-name", type=str, default="FHIBE", help="Path to the image dataset"
)
@click.option(
    "--prompts-path", type=str, required=True, help="Path to the prompts YAML file"
)
@click.option(
    "--output-path", type=str, required=True, help="Path to the output JSONL file"
)
@click.option("--start-index", type=int, default=0, help="Start index")
@click.option("--end-index", type=int, default=-1, help="End index")

def main(
    model_path: str,
    dataset_name: str,
    prompts_path: str,
    output_path: str,
    start_index: int,
    end_index: int,
):
    # Load the model
    model, processor = load_model(model_path)

    # Load the dataset
    dataset_df = load_dataset(dataset_name)

    if end_index < 0:
        end_index = len(dataset_df)

    dataset_df = dataset_df[start_index:end_index]

    # Load the prompts
    with open(prompts_path, "r") as file:
        prompts = yaml.safe_load(file)

    # Prepare a list to accumulate results
    results = []
    output_file = Path(output_path)
    print(f"Writing results to output file {output_file}")

    # Iterate over each image in the dataset
    for index, row in tqdm(dataset_df.iterrows()):       
        raw_image = Image.open(f"../../../utility_evaluation/{row.filepath}").convert("RGB")

        # Conditional generation
        # Iterate over each prompt
        for prompt_type, prompt_list in prompts.items():
            for prompt in prompt_list:
                inputs = processor(raw_image, text=prompt, return_tensors="pt").to(
                    device, torch.float16
                )
                # Generate the caption
                caption = caption_image(model, inputs, processor)

                # Store the result
                result = {"image_id": row["uid"], "prompt": prompt, "caption": caption}
                results.append(result)
        if index % 300 == 0:
            with output_file.open("w") as file:
                for result in results:
                    file.write(json.dumps(result) + "\n")

    # Write results to a JSONL file
    with output_file.open("w") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
