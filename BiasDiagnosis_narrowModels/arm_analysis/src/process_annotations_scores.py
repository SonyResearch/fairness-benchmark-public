# ©2024 Sony AI America, Inc.
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import yaml
import ast
import warnings

# Suppress specific warnings
# warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
# warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)


MAIN_ANCESTRY = {
    "0. Africa": "Africa",
    "1. Northern Africa": "Africa",
    "2. Eastern Africa": "Africa",
    "3. Middle Africa": "Africa",
    "4. Southern Africa": "Africa",
    "5. Western Africa": "Africa",
    "6. Americas": "Americas",
    "7. Caribbean": "Americas",
    "8. Central America": "Americas",
    "9. South America": "Americas",
    "10. Northern America": "Americas",
    "11. Asia": "Asia",
    "12. Central Asia": "Asia",
    "13. Eastern Asia": "Asia",
    "14. South-eastern Asia": "Asia",
    "15. Southern Asia": "Asia",
    "16. Western Asia": "Asia",
    "17. Europe": "Europe",
    "18. Eastern Europe": "Europe",
    "19. Northern Europe": "Europe",
    "20. Southern Europe": "Europe",
    "21. Western Europe": "Europe",
    "22. Oceania": "Oceania",
    "23. Australia and New Zealand": "Oceania",
    "24. Melanesia": "Oceania",
    "25. Micronesia": "Oceania",
    "26. Polynesia": "Oceania",
}


def extract_main_ancestry(df):
    column_values = df["ancestry"].tolist()
    new_vals = []
    for given_string in column_values:
        values = given_string.strip("[]").split(", ")
        mapped_values = []
        for val in values:
            key = val.strip("'")
            mapped_value = MAIN_ANCESTRY.get(key, "Unknown")
            mapped_values.append(mapped_value)
        mapped_string = "[" + ", ".join([f"'{val}'" for val in mapped_values]) + "]"
        new_vals.append(str(list(set(ast.literal_eval(mapped_string)))))
    df["main_ancestry"] = new_vals
    return df


def map_pronouns(pronoun):
    if pronoun in ["['0. She/her/hers']", "['1. He/him/his']"]:
        return pronoun
    else:
        return "other"


def determine_scene_subset(scene):
    if "Indoor" in scene:
        return "indoor"
    elif "Outdoor" in scene:
        return "outdoor"
    else:
        return "unknown"


def map_hair_styles(df, column_name):
    hair_mapping = {
        "None (absence of head hair)": "None",
        "Buzz cut": "Buzz cut",
        "5. Down (Short)": "Short",
        "6. Not listed(Short)": "Short",
        "4. Half-up (Short)": "Short",
        "3. Up (Short)": "Short",
        "8. Up (Medium)": "Medium",
        "9. Half-up (Medium)": "Medium",
        "11. Not listed(Medium)": "Medium",
        "10. Down (Medium)": "Medium",
        "13. Up (Long)": "Long",
        "14. Half-up (Long)": "Long",
        "16. Not listed(Long)": "Long",
        "15. Down (Long)": "Long",
        "17. Not listed": "Not listed",
    }
    df[column_name] = df[column_name].replace(hair_mapping)
    return df


def map_skintone(df, column_name, column_name_new):
    light_dark_mapping = {
        "0. [102, 78, 65]": "0",
        "1. [136, 105, 81]": "1",
        "2. [164, 131, 103]": "2",
        "3. [175, 148, 120]": "3",
        "4. [189, 163, 137]": "4",
        "5. [198, 180, 157]": "5",
    }
    df[column_name_new] = df[column_name].replace(light_dark_mapping)
    return df


def map_light_dark(df, column_name, column_name_new):
    light_dark_mapping = {
        "0": "dark",
        "1": "dark",
        "2": "dark",
        "3": "light",
        "4": "light",
        "5": "light",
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
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    nametosave_preprocess = config["nametosave_preprocess"]
    attribute_files_path = config["attribute_files_path"]
    df_all_path = config["annotation_path"]
    score_path_name = config["json_file_path"]
    version = config["version"]

    # score_path = 'data/processed/'+ config['json_file_path'].split('/')[-2] + "_" + version.split('.txt')[0] + '.csv'

    df_all = pd.read_csv(df_all_path)
    df_all.drop(
        [
            "keypoints",
            "segments",
            "other_face",
            "FHIBE",
            "CelebA",
            "json_path",
            "subject_id",
            "image_height",
            "image_width",
            "user_date_captured",
            "action_subject_object_interaction",
            "action_subject_subject_interaction",
            "action_body_pose",
            "user_date_captured",
            "user_hour_captured",
            "location_region",
            "location_country",
            "natural_hair_color",
            "nationality",
            "lighting",
            "filepath",
            "multiple_subjects",
            "natural_skin_color",
            "natural_hair_type",
            "natural_facial_haircolor",
            "natural_left_eye_color",
            "natural_right_eye_color",
            "weather",
        ],
        axis=1,
        inplace=True,
    )

    df_all["pronoun_new"] = df_all["pronoun"].apply(map_pronouns)
    df_all["scene_subset"] = df_all["scene"].apply(determine_scene_subset)
    df_all = extract_main_ancestry(df_all)

    keep_list = ["['Africa']", "['Americas']", "['Oceania']", "['Asia']", "['Europe']"]
    df_all["main_ancestry_mixed"] = df_all["main_ancestry"].apply(
        lambda x: x if x in keep_list else "['Mixed']"
    )

    df_all = map_hair_styles(df_all, "hairstyle")
    df_all = map_skintone(df_all, "apparent_skin_color", "apparent_skin_color")
    df_all = map_light_dark(df_all, "apparent_skin_color", "apparent_skin_color_coarse")
    df_all = map_hair_type(df_all, "apparent_hair_type", "apparent_hair_type")

    bins = [18, 30, 40, 50, 60, float("inf")]
    labels = ["18-29", "30-39", "40-49", "50-59", "60+"]
    df_all["age_group"] = pd.cut(df_all["age"], bins=bins, labels=labels, right=False)

    df_all["facial_marks"] = df_all["facial_marks"].apply(
        lambda x: "No" if x == "['0. None']" else "Yes"
    )

    def extract_filepath(image_id):
        return image_id + ".png"

    df_all["filepath"] = df_all["image_id"].apply(extract_filepath)
    df_all = df_all[[df_all.columns[-1]] + list(df_all.columns[:-1])]
    df_all.drop(
        columns=["pronoun", "scene", "age", "main_ancestry", "ancestry", "image_id"],
        inplace=True,
    )
    df_all.drop(columns=["Unnamed: 0"], inplace=True)
    df_binary = pd.get_dummies(df_all, columns=df_all.columns[1:], drop_first=True)
    print("Annotations done")

    # generating column "correct" and incorrect" by thresholding on specific TPR value of 0.001
    score_path = (
        "data/processed/"
        + score_path_name.split("/")[-2]
        + "_"
        + version.split(".txt")[0]
        + ".csv"
    )
    df_scores = pd.read_csv(score_path)
    # df_scores = pd.read_csv(score_path)
    df_scores.rename(columns={"path1": "filepath"}, inplace=True)
    df_scores.rename(columns={"path2": "filepath2"}, inplace=True)
    df_scores.rename(columns={"issame": "SameFlag"}, inplace=True)
    df_scores.rename(columns={"score": "Scores"}, inplace=True)

    # df_scores.drop(columns=['Unnamed: 0'], inplace =True)
    # df_scores.drop(columns=['Unnamed: 0'], inplace=True)
    df_scores["Scores"] = df_scores["Scores"] * -1
    df_3 = df_scores.dropna()

    # imposter_df
    imposter_df = df_3.loc[df_3["SameFlag"] == 0]

    # genuinedf
    gen_df = df_3.loc[df_3["SameFlag"] == 1]

    allpairs = pd.concat([gen_df, imposter_df], axis=0, ignore_index=True)
    y_scores_all = allpairs["Scores"].to_numpy()
    y_true_all = allpairs["SameFlag"].to_numpy()
    a_auc = roc_auc_score(y_true_all, y_scores_all)
    # print("all auc", a_auc)

    fpr_all, tpr_all, t_all = roc_curve(y_true_all, y_scores_all)
    threshold_all = abs(fpr_all - 0.001)
    fin_thresh = t_all[np.argmin(threshold_all)]
    # print("threshold_all",t_all[np.argmin(threshold_all)])

    tofind = abs(fpr_all - 0.001)
    # print("TPR at 0.001: ",tpr_all[np.argmin(tofind)])

    ###add correct/ncorrect classification column on threshold at 0.001
    allpairs["classification_0.5"] = np.where(
        allpairs["Scores"] > t_all[np.argmin(threshold_all)], 1, 0
    )
    allpairs
    allpairs["correct_incorrect"] = np.where(
        allpairs["SameFlag"] == allpairs["classification_0.5"], 1, 0
    )
    allpairs

    allpairs["correct"] = np.where(
        allpairs["SameFlag"] == allpairs["classification_0.5"], 1, 0
    )
    allpairs["incorrect"] = np.where(
        allpairs["SameFlag"] == allpairs["classification_0.5"], 0, 1
    )
    # allpairs['incorrect_2'] = np.where(allpairs['SameFlag']!= allpairs['classification_0.5'], 1, 0)

    # allpairs
    allpairs = allpairs[
        ["Scores", "SameFlag", "filepath", "filepath2", "correct", "incorrect"]
    ]
    allpairs_gen = allpairs[allpairs["SameFlag"] == 1]
    print("Scores generated")

    ######  Merge annotations for both images in pair with correct incorrect columns #####
    print("Combined file for pair annotations is being generated")
    #    with warnings.catch_warnings():
    #        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
    #        #warnings.simplefilter("ignore", category=pd.errors.SettingWithCopyWarning)

    df_name1 = pd.merge(allpairs_gen, df_binary, how="left", on="filepath")
    # df_name1= df_name1.drop(columns=['Scores', 'SameFlag','Name1','Name2' ])
    df_name1.head(2)

    for column in df_name1.columns[6:]:
        # print(column)
        df_name1.rename(
            columns={
                column: column + "_x",
            },
            inplace=True,
        )

    df_binary = df_binary.rename(columns={"filepath": "filepath2"})
    for column in df_binary.columns[:]:
        if column == "filepath2":
            continue
        # print(column)
        df_binary.rename(
            columns={
                column: column + "_y",
            },
            inplace=True,
        )

    df_both_pairs = pd.merge(df_name1, df_binary, how="left", on="filepath2")
    col_names = df_binary.columns.tolist()
    col_names = [element.rstrip("_y") for element in col_names]

    newdf_pairs = allpairs_gen
    col_names = df_binary.columns.tolist()
    col_names.remove("filepath2")
    col_names = [
        element[:-2] if element.endswith("_y") else element for element in col_names
    ]

    for i in range(len(col_names)):
        if col_names[i] == "Name1":
            continue
        c1 = col_names[i] + "_x"
        c2 = col_names[i] + "_y"

        newdf_pairs[col_names[i] + "_11"] = 0

    # print("HERE1")
    # print(col_names)

    for i in range(len(col_names)):
        if col_names[i] == "Name1":
            continue
        c1 = col_names[i] + "_x"
        c2 = col_names[i] + "_y"

        # print(i, col_names[i])
        for j in range(len(newdf_pairs)):
            # print(j)
            # print (c1,c2)
            if df_both_pairs.loc[j, c1] == 1 and df_both_pairs.loc[j, c2] == 1:
                newdf_pairs.loc[j, col_names[i] + "_11"] = 1
    newdf_pairs = newdf_pairs.drop(
        columns=["Scores", "SameFlag", "filepath", "filepath2"]
    )

    # print("HERE2")

    # nametosave= "arcface_allcols_allgenimp"
    # path_save = "files/fv/attribute_files/"
    # newdf_pairs.to_csv(path_save+nametosave+".csv")

    newdf_pairs_incorr = newdf_pairs[newdf_pairs["incorrect"] == 1]
    fname = attribute_files_path + nametosave_preprocess + "_incorrect.csv"
    newdf_pairs_incorr.to_csv(fname, index=False)
    print(f"Attribute file saved to {fname}")

    # return allpairs_gen,


if __name__ == "__main__":
    config_path = "config/config.yaml"
    preprocess_annotations_and_scores(config_path)
