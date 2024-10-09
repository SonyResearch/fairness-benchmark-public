# ©2024 Sony AI America, Inc.

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import yaml
import ast
import warnings
import json
import matplotlib.pyplot as plt

# Suppress specific warnings
#warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
#warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)


MAIN_ANCESTRY = {
    '0. Africa': 'Africa',
    '1. Northern Africa': 'Africa',
    '2. Eastern Africa': 'Africa',
    '3. Middle Africa': 'Africa',
    '4. Southern Africa': 'Africa',
    '5. Western Africa': 'Africa',
    '6. Americas': 'Americas',
    '7. Caribbean': 'Americas',
    '8. Central America': 'Americas',
    '9. South America': 'Americas',
    '10. Northern America': 'Americas',
    '11. Asia': 'Asia',
    '12. Central Asia': 'Asia',
    '13. Eastern Asia': 'Asia',
    '14. South-eastern Asia': 'Asia',
    '15. Southern Asia': 'Asia',
    '16. Western Asia': 'Asia',
    '17. Europe': 'Europe',
    '18. Eastern Europe': 'Europe',
    '19. Northern Europe': 'Europe',
    '20. Southern Europe': 'Europe',
    '21. Western Europe': 'Europe',
    '22. Oceania': 'Oceania',
    '23. Australia and New Zealand': 'Oceania',
    '24. Melanesia': 'Oceania',
    '25. Micronesia': 'Oceania',
    '26. Polynesia': 'Oceania'
}

def extract_main_ancestry(df):
    column_values = df['ancestry'].tolist()
    new_vals = []
    for given_string in column_values:
        values = given_string.strip("[]").split(", ")
        mapped_values = []
        for val in values:
            key = val.strip("'")
            mapped_value = MAIN_ANCESTRY.get(key, 'Unknown')
            mapped_values.append(mapped_value)
        mapped_string = "[" + ", ".join([f"'{val}'" for val in mapped_values]) + "]"
        new_vals.append(str(list(set(ast.literal_eval(mapped_string)))))
    df['main_ancestry'] = new_vals
    return df

def map_pronouns(pronoun):
    if pronoun in ["['0. She/her/hers']", "['1. He/him/his']"]:
        return pronoun
    else:
        return "other"

def determine_scene_subset(scene):
    if 'Indoor' in scene:
        return 'indoor'
    elif 'Outdoor' in scene:
        return 'outdoor'
    else:
        return 'unknown'

def map_hair_styles(df, column_name):
    hair_mapping = {
        'None (absence of head hair)': 'None',
        'Buzz cut': 'Buzz cut',
        '5. Down (Short)': 'Short',
        '6. Not listed(Short)': 'Short',
        '4. Half-up (Short)': 'Short',
        '3. Up (Short)': 'Short',
        '8. Up (Medium)': 'Medium',
        '9. Half-up (Medium)': 'Medium',
        '11. Not listed(Medium)': 'Medium',
        '10. Down (Medium)': 'Medium',
        '13. Up (Long)': 'Long',
        '14. Half-up (Long)': 'Long',
        '16. Not listed(Long)': 'Long',
        '15. Down (Long)': 'Long',
        '17. Not listed': 'Not listed'
    }
    df[column_name] = df[column_name].replace(hair_mapping)
    return df

def map_skintone(df, column_name, column_name_new):
    light_dark_mapping = {
        '0. [102, 78, 65]': '0',
        '1. [136, 105, 81]': '1',
        '2. [164, 131, 103]': '2',
        '3. [175, 148, 120]': '3',
        '4. [189, 163, 137]': '4',
        '5. [198, 180, 157]': '5'
    }
    df[column_name_new] = df[column_name].replace(light_dark_mapping)
    return df

def map_light_dark(df, column_name, column_name_new):
    light_dark_mapping = {
        '0': 'dark',
        '1': 'dark',
        '2': 'dark',
        '3': 'light',
        '4': 'light',
        '5': 'light'
    }
    df[column_name_new] = df[column_name].replace(light_dark_mapping)
    return df

def map_hair_type(df, column_name, column_name_new):
    hair_type = {
        "6. Dreadlocks": "5. Not listed",
        "6. Braided": "5. Not listed",
        "6. Twisted coils": "5. Not listed",
        "6. Bantu knots": "5. Not listed",
        "6. Coiled braided hair": "5. Not listed",
        "6. Straight up braids ": "5. Not listed",
        "6. Red cornrows ": "5. Not listed",
        "6. Braids": "5. Not listed",
        "6. Coiled braided hair ": "5. Not listed",
        "6. braided": "5. Not listed",
    }
    df[column_name_new] = df[column_name].replace(hair_type)
    return df

def preprocess_annotations_and_scores(config_path):
    with open(config_path, 'r') as config_file:
        config = yaml.safe_load(config_file)

    score_path = config['json_file_path'] 
    df_all_path = config['annotation_path']
    nametosave_preprocess = config['nametosave_preprocess']
    attribute_files_path = config['attribute_files_path']
    
    

    #score_path = 'data/processed/'+ config['json_file_path'].split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'

    df_all = pd.read_csv(df_all_path)
    relevantCols = ['image_id', 'scene', 'camera_position', 'camera_distance',
       'age', 'ancestry', 'pronoun', 'apparent_skin_color', 'hairstyle',
       'apparent_hair_type', 'apparent_hair_color', 'facial_hairstyle',
       'apparent_facial_haircolor', 'apparent_left_eye_color',
       'apparent_right_eye_color', 'facial_marks', 'head_pose']
    df_all = df_all[relevantCols]
    '''
    df_all.drop([
        'keypoints', 'segments', 'other_face', 'FHIBE', 'CelebA', 'json_path',
        'subject_id', 'image_height', 'image_width', 'user_date_captured',
        'action_subject_object_interaction', 'action_subject_subject_interaction',
        'action_body_pose', 'user_date_captured', 'user_hour_captured',
        'location_region', 'location_country', 'natural_hair_color', 'nationality',
        'lighting', 'filepath', 'multiple_subjects', 'natural_skin_color',
        'natural_hair_type', 'natural_facial_haircolor', 'natural_left_eye_color',
        'natural_right_eye_color', 'weather'
    ], axis=1, inplace=True)
    '''
    df_all['pronoun_new'] = df_all['pronoun'].apply(map_pronouns)
    df_all['scene_subset'] = df_all['scene'].apply(determine_scene_subset)
    df_all = extract_main_ancestry(df_all)

    keep_list = ["['Africa']", "['Americas']", "['Oceania']", "['Asia']", "['Europe']"]
    df_all['main_ancestry_mixed'] = df_all['main_ancestry'].apply(lambda x: x if x in keep_list else "['Mixed']")

    df_all = map_hair_styles(df_all, 'hairstyle')
    df_all = map_skintone(df_all, 'apparent_skin_color', 'apparent_skin_color')
    df_all = map_light_dark(df_all, 'apparent_skin_color', 'apparent_skin_color_coarse')
    df_all = map_hair_type(df_all, 'apparent_hair_type', 'apparent_hair_type')

    bins = [18, 30, 40, 50, 60, float('inf')]
    labels = ['18-29', '30-39', '40-49', '50-59', '60+']
    df_all['age_group'] = pd.cut(df_all['age'], bins=bins, labels=labels, right=False)

    df_all['facial_marks'] = df_all['facial_marks'].apply(lambda x: 'No' if x == "['0. None']" else 'Yes')

    def extract_filepath(image_id):
        return image_id + '.png'

    df_all['filepath'] = df_all['image_id'].apply(extract_filepath)
    df_all = df_all[[df_all.columns[-1]] + list(df_all.columns[:-1])]
    df_all.drop(columns=['pronoun', 'scene', 'age', 'main_ancestry', 'ancestry', 'image_id'], inplace=True)
    #df_all.drop(columns=['Unnamed: 0'], inplace =True)
    df_binary = pd.get_dummies(df_all, columns=df_all.columns[1:], drop_first=True)
    df_binary.rename(columns={'filepath': 'image_id'}, inplace=True)
    print("Annotations done")

    
    #generating column "correct" and incorrect" by thresholding on specific threshold =0.8
    # score_path = 'data/processed/'+ score_path_name.split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'
    with open(score_path, 'r') as file:
    # Load the JSON data
        data = json.load(file)

    df = pd.DataFrame(data).T
    # Calculate the mean of each row and assign it to the "total" column
    df['total'] = df.mean(axis=1)
    # Rename filepath column name
    df.reset_index(inplace=True)
    df.rename(columns={'index': 'relative_filepath'}, inplace=True)

    def extract_image_id(filepath):
        parts = filepath.split('/')[-1]
        parts_2 = parts.split("faces_crop_and_align_")[-1]
        return parts_2

    df['image_id'] = df['relative_filepath'].apply(extract_image_id)
    df_scores =df[['image_id','total']]

    # Visualise score distribution
    plt.figure(figsize=(8, 6))
    plt.hist(df_scores['total'], bins=10, color='skyblue', edgecolor='black')
    plt.title('Distribution of Total')
    plt.xlabel('Total')
    plt.ylabel('Frequency')
    plt.grid(True)
    plt.show()

    #tobinarise correct/incorrect
    threshold = config['threshold']
    # Create the 'correct' column
    df_scores['correct'] = (df_scores['total'] > threshold).astype(int)

    # Create the 'incorrect' column
    df_scores['incorrect'] = (df_scores['total'] < threshold).astype(int)

    # Get distribution for 'incorrect' column
    incorrect_distribution = df_scores['incorrect'].value_counts()

    print("score file generated")

    df_3 = pd.merge(df_scores, df_binary, on='image_id', how='inner')
    df_3 = df_3.dropna()
    

    df_3 = df_3.drop(columns=['image_id','total'])
    fname = attribute_files_path + nametosave_preprocess
    df_3.to_csv(fname, index=False)
    print(f"Attribute file saved to {fname}")



if __name__ == "__main__":
    config_path = 'config/config_fp.yaml'
    preprocess_annotations_and_scores(config_path)
