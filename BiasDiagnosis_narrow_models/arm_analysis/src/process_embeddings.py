# ©2024 Sony AI America, Inc.

import pandas as pd
import numpy as np
import json
import yaml
import random

def process_embeddings(config_path):
    with open(config_path, 'r') as config_file:
        config = yaml.safe_load(config_file)

    json_file_path = config['json_file_path']
    version = config['version']

    random.seed(4112)

    # Load model outputs containing embeddings from [ArcFace/others]
    with open(json_file_path, 'r') as file:
        model_outputs = json.load(file)

    # Load the pairs using the protocol pair files
    combined_list = []
    with open("data/protocol/" + version, 'r') as file:
        combined_list = [line.strip() for line in file]

    #print (combined_list [0:10])
    # Generate dist/scores for each pair
    batch_size = 50000
    all_dist = np.empty(len(combined_list))

    # Loop over the list in batches
    for i in range(0, len(combined_list), batch_size):
        batch = combined_list[i:i + batch_size]

        dist = []
        dictpath = 'data/processed/fhibe_face_crop_align/aligned_face_verification_arcface/' + combined_list[0].split(' ')[0]
        # dictpath = 'data/processed/fhibe_face_crop_align/arcface_aligned/images/' + combined_list[0].split(' ')[0]
        
        #print (dictpath)

        embeddings1 = np.zeros((len(batch), len(model_outputs[dictpath]['detections'])))
        embeddings2 = np.zeros((len(batch), len(model_outputs[dictpath]['detections'])))

        for pair_i, paired_paths in enumerate(batch):
            dictpath0 = 'data/processed/fhibe_face_crop_align/aligned_face_verification_arcface/' + paired_paths.split(' ')[0]
            dictpath1 = 'data/processed/fhibe_face_crop_align/aligned_face_verification_arcface/' + paired_paths.split(' ')[1]
            #dictpath0 = 'data/processed/fhibe_face_crop_align/arcface_aligned/images/' + paired_paths.split(' ')[0]
            #dictpath1 = 'data/processed/fhibe_face_crop_align/arcface_aligned/images/' + paired_paths.split(' ')[1]

            embeddings1[pair_i] = np.array(model_outputs[dictpath0]["detections"])
            embeddings2[pair_i] = np.array(model_outputs[dictpath1]["detections"])

        dist = (embeddings1 * embeddings2).sum(1)
        dist = dist * (-1)

        all_dist[i:i + batch_size] = dist

    # Create a DataFrame with the scores
    df_scores = pd.DataFrame({'list_column': combined_list})
    df_scores = df_scores['list_column'].str.split(expand=True)
    df_scores['dist'] = all_dist

    df_scores.rename(columns={0: 'path1', 1: 'path2', 2: 'issame', 'dist': 'score'}, inplace=True)

    fname = 'data/processed/' + json_file_path.split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'
    df_scores.to_csv(fname, index=False)

    print(f"Scores saved to {fname}")
