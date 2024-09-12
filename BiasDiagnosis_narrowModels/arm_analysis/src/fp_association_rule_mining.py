# ©2024 Sony AI America, Inc.
import os
import glob
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
import yaml


def association_rule_mining(config_path):
    with open(config_path, "r") as config_file:
        config = yaml.safe_load(config_file)

    attribute_files_path = config["attribute_files_path"]
    arm_results_path = config["arm_output_path"]

    files = glob.glob(os.path.join(attribute_files_path, "*.csv"))

    for file in files:
        print("Processing file:", file)
        df = pd.read_csv(file)
        # df = df.drop(columns=["Unnamed: 0"])
        df = df.astype(bool)

        # Generate frequent item sets using FP Growth
        frequent_itemsets = fpgrowth(df, min_support=0.05, use_colnames=True)
        del df
        print("Frequent itemsets generation done")

        # Find association rules
        final = association_rules(
            frequent_itemsets, metric="confidence", min_threshold=0.01
        )
        # print("Association rules shape:", final.shape)

        # Sort by confidence
        sorted_df = final.sort_values(by=["confidence"], ascending=False)
        to_save_path = os.path.join(arm_results_path, os.path.basename(file))
        sorted_df.to_csv(to_save_path, index=False)
        del final, frequent_itemsets
        print("Saved results to:", to_save_path)


if __name__ == "__main__":
    config_path = "config/config_fp.yaml"
    association_rule_mining(config_path)
