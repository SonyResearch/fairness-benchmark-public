# ©2024 Sony AI America, Inc.
import pandas as pd
import glob
import os
import yaml


def process_and_save_results(config_path):  # , path_results, output_directory):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    path_results = config["arm_output_path"]

    output_directory = config["results_directory_arm"]
    # Find all CSV files in the directory
    files_results = glob.glob(os.path.join(path_results, "*.csv"))

    # Iterate over each file
    for filepath_csv in files_results:
        filename = os.path.basename(filepath_csv)
        print(f"Processing file: {filename}")

        # Read CSV file
        df_arm_fem = pd.read_csv(filepath_csv)
        name_file = filename

        # Drop unnecessary column
        # df_arm_fem = df_arm_fem.drop(columns=["Unnamed: 0"])

        # Sort dataframe by 'antecedent support' in descending order
        sorted_df = df_arm_fem.sort_values(by=["antecedent support"], ascending=False)

        # UNCOMMENT FOR SINGLE ATTRIBUTE Process and save single 'incorrect' antecedents
        """
        incorr_single = sorted_df[sorted_df['consequents'] == 'frozenset({\'incorrect\'})']
        incorr_single = incorr_single[~incorr_single['antecedents'].str.contains('pronoun')]
        to_save_single = os.path.join(output_directory, f"single_{name_file}")
        incorr_single.to_csv(to_save_single, index=False)
        print(f"Saved single results to: {to_save_single}")
        """

        # Process and save unrestricted 'incorrect' antecedents
        incorr_unrestricted = sorted_df[
            sorted_df["consequents"] == "frozenset({'incorrect'})"
        ]
        to_save_unrestricted = os.path.join(
            output_directory, f"unrestricted_{name_file}"
        )
        incorr_unrestricted.to_csv(to_save_unrestricted, index=False)
        print(f"Saved unrestricted results to: {to_save_unrestricted}")

        return incorr_unrestricted[["antecedents", "consequents"]]


if __name__ == "__main__":
    import sys
    # if len(sys.argv) < 3:
    #    print("Usage: python process_results.py <path_results> <output_directory>")
    #    sys.exit(1)

    # path_results = sys.argv[1]
    # output_directory = sys.argv[2]
    config_path = "config/config_fp.yaml"
    process_and_save_results(config_path)
