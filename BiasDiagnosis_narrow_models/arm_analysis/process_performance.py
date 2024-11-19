# ©2024 Sony AI America, Inc.


import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import yaml
import ast
import warnings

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

def map_hair_styles_num(df, column_name, newcol):
    # Define the mapping dictionary
    hair_mapping_num = {
        '0. None' : 0,
        '1. Buzz cut': 1,
        'Short': 2,
        'Medium': 3,
        'Long': 4,
        'Not listed': 100,
        '18. Free-text': 100
    }
    
    # Apply the mapping to the specified column
    df[newcol] = df[column_name].replace(hair_mapping_num)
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

# Function to map the values
def map_values_marks(value):
    if value == "['0. None']":
        return 'No'
    else:
        return "yes"


def process_performance(config_path):
    with open(config_path, 'r') as config_file:
        config = yaml.safe_load(config_file)

    nametosave_preprocess = config['nametosave_preprocess']
    attribute_files_path = config['attribute_files_path']
    df_all_path = config['annotation_path']
    score_path_name = config['json_file_path'] 
    version = config['version']

    #score_path = 'data/processed/'+ config['json_file_path'].split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'

    df_all = pd.read_csv(df_all_path)
    '''
    df_all.drop(['keypoints',
     'segments',
     'other_face',
     'FHIBE',
     'CelebA',
     'json_path',
     'subject_id',
     'image_height',
     'image_width',
     'user_date_captured',
     'action_subject_object_interaction',
     'action_subject_subject_interaction',
     'action_body_pose',
     'user_date_captured',
     'user_hour_captured',
     'location_region',
     'location_country',
     'natural_hair_color',
     'nationality','lighting',
     'filepath',
     'multiple_subjects', 
     'natural_skin_color', 
     'natural_hair_type', 
     'natural_facial_haircolor',
     'natural_left_eye_color',
     'natural_right_eye_color'], axis=1,  inplace=True)
    '''
    relevantCols = ['image_id', 'filepath','scene', 'camera_position', 'camera_distance',
       'age', 'ancestry', 'pronoun', 'apparent_skin_color', 'hairstyle',
       'apparent_hair_type', 'apparent_hair_color', 'facial_hairstyle',
       'apparent_facial_haircolor', 'apparent_left_eye_color',
       'apparent_right_eye_color', 'facial_marks', 'head_pose']
    df_all = df_all[relevantCols]
    


    df_all['pronoun_new'] = df_all['pronoun'].apply(map_pronouns)
    df_all['scene_subset'] = df_all['scene'].apply(determine_scene_subset)
    df_all = extract_main_ancestry(df_all)

    keep_list = ["['Africa']", "['Americas']", "['Oceania']", "['Asia']", "['Europe']"]
    df_all['main_ancestry_mixed'] = df_all['main_ancestry'].apply(lambda x: x if x in keep_list else "['Mixed']")

    df_all = map_hair_styles(df_all, 'hairstyle')
    df_all = map_skintone(df_all, 'apparent_skin_color', 'apparent_skin_color')
    df_all = map_light_dark(df_all, 'apparent_skin_color', 'apparent_skin_color_coarse')
    df_all = map_hair_type(df_all, 'apparent_hair_type', 'apparent_hair_type')
    df_all = map_hair_styles_num(df_all, 'hairstyle', 'hairstyle_num')
    df_all['facial_marks'] = df_all['facial_marks'].apply(map_values_marks)

    bins = [18, 30, 40, 50, 60, float('inf')]
    labels = ['18-29', '30-39', '40-49', '50-59', '60+']
    df_all['age_group'] = pd.cut(df_all['age'], bins=bins, labels=labels, right=False)

    df_all['facial_marks'] = df_all['facial_marks'].apply(lambda x: 'No' if x == "['0. None']" else 'Yes')

    def extract_filepath(filepath):        
        return filepath.split('downsampled/')[-1]

    df_all['filepath'] = df_all['filepath'].apply(extract_filepath)
    df_all = df_all[['filepath'] + [col for col in df_all.columns if col != 'filepath']]
    
    df_all.drop(columns=['pronoun', 'scene', 'age', 'main_ancestry', 'ancestry', 'image_id'], inplace=True)
    #df_all.drop(columns=['Unnamed: 0'], inplace =True)
    df_binary = pd.get_dummies(df_all, columns=df_all.columns[1:], drop_first=True)
    print("Annotations done")
    
    #generating column "correct" and incorrect" by thresholding on specific TPR value of 0.001
    score_path = 'data/processed/'+ score_path_name.split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'
    df_scores = pd.read_csv(score_path)
    #df_scores = pd.read_csv(score_path)
    df_scores.rename(columns={'path1': 'filepath'}, inplace=True)
    df_scores.rename(columns={'path2': 'filepath2'}, inplace=True)
    df_scores.rename(columns={'issame': 'SameFlag'}, inplace=True)
    df_scores.rename(columns={'score': 'Scores'}, inplace=True)

    #df_scores.drop(columns=['Unnamed: 0'], inplace =True)
    #df_scores.drop(columns=['Unnamed: 0'], inplace=True)
    df_scores['Scores'] =df_scores['Scores']*-1
    df_3= df_scores.dropna()

    #imposter_df
    imposter_df = df_3.loc[df_3['SameFlag'] == 0]

    #genuinedf
    gen_df = df_3.loc[df_3['SameFlag'] == 1]

    allpairs = pd.concat([gen_df, imposter_df],axis =0, ignore_index=True)
    y_scores_all = allpairs['Scores'].to_numpy()
    y_true_all = allpairs['SameFlag'].to_numpy()
    a_auc = roc_auc_score(y_true_all, y_scores_all)
    #print("all auc", a_auc)

    fpr_all, tpr_all, t_all = roc_curve(y_true_all, y_scores_all)
    threshold_all= abs(fpr_all-0.001)
    fin_thresh = t_all[np.argmin(threshold_all)]
    #print("threshold_all",t_all[np.argmin(threshold_all)])

    tofind = abs(fpr_all-0.001)
    #print("TPR at 0.001: ",tpr_all[np.argmin(tofind)])

    ###add correct/ncorrect classification column on threshold at 0.001
    allpairs['classification_0.5']= np.where(allpairs['Scores']> t_all[np.argmin(threshold_all)], 1, 0)
    allpairs
    allpairs['correct_incorrect']= np.where(allpairs['SameFlag']== allpairs['classification_0.5'], 1, 0)
    allpairs

    allpairs['correct'] = np.where(allpairs['SameFlag']== allpairs['classification_0.5'], 1, 0)
    allpairs['incorrect'] = np.where(allpairs['SameFlag']== allpairs['classification_0.5'], 0, 1)
    #allpairs['incorrect_2'] = np.where(allpairs['SameFlag']!= allpairs['classification_0.5'], 1, 0)

    #allpairs
    allpairs = allpairs[["Scores","SameFlag","filepath","filepath2","correct","incorrect"]]
    allpairs_gen=allpairs[allpairs['SameFlag']==1]
    allpairs_gen_same = allpairs_gen.copy()

    print("Scores generated")

    print("Processing annotations for attribute analysis")

    for attr_col in df_all.columns[1:]:
    #print(attr_col)
    
        if attr_col =="hairstyle_num":
            for index, row in allpairs_gen.iterrows():
            
                #list_attr = []
                #print (row['filepath'])

                # Find the corresponding row in df_all for filepath1 value in df_gen
                df_all_row1 = df_all[df_all['filepath'] == row['filepath']]
                #print(df_all_row1)
                #break
                if not df_all_row1.empty:
                    #list_attr.append(df_all_row1[attr_col].iloc[0])
                    val1 = df_all_row1[attr_col].iloc[0]

                # Find the corresponding row in df_all for filepath2 value in df_gen
                df_all_row2 = df_all[df_all['filepath'] == row['filepath2']]
                if not df_all_row2.empty:
                    #list_attr.append(df_all_row2[attr_col].iloc[0])
                    val2 = df_all_row2[attr_col].iloc[0]

                # Sort list_attr
                val_e = abs(int(val1)-int(val2))
                
                 # Join the elements of list_attr into a single string with a delimiter
                #list_attr_str = ','.join(map(str, list_attr))
                
                # Update df_gen with the sorted list_attr in a single cell
                allpairs_gen.at[index, attr_col] = val_e
                allpairs_gen_same.at[index, attr_col] = val_e

        else:
            # Iterate over each row in df_gen
            for index, row in allpairs_gen.iterrows():
                #continue
                list_attr = []
                #print (row['filepath'])

                # Find the corresponding row in df_all for filepath1 value in df_gen
                df_all_row1 = df_all[df_all['filepath'] == row['filepath']]
                #print(df_all_row1)
                #break
                if not df_all_row1.empty:
                    list_attr.append(df_all_row1[attr_col].iloc[0])
                    val1 = df_all_row1[attr_col].iloc[0]

                # Find the corresponding row in df_all for filepath2 value in df_gen
                df_all_row2 = df_all[df_all['filepath'] == row['filepath2']]
                if not df_all_row2.empty:
                    list_attr.append(df_all_row2[attr_col].iloc[0])
                    val2 = df_all_row2[attr_col].iloc[0]

                # Sort list_attr
                list_attr.sort()

                # Join the elements of list_attr into a single string with a delimiter
                list_attr_str = ','.join(map(str, list_attr))

                if val1 == val2:
                    val_e = "Same"
                else:
                    val_e = "Different"


                # Update df_gen with the sorted list_attr in a single cell
                allpairs_gen.at[index, attr_col] = list_attr_str
                allpairs_gen_same.at[index, attr_col] = val_e

    return allpairs_gen, allpairs_gen_same


if __name__ == "__main__":
    config_path = 'config/config.yaml'
    process_performance(config_path)
