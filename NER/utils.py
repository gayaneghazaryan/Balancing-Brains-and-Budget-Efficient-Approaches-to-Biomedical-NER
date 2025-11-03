import os
import pandas as pd

def top3_f1_summary(folder_path, f1_column_name="f1"):
    summary = []

    for fname in os.listdir(folder_path):
        if fname.endswith(".csv"):
            full_path = os.path.join(folder_path, fname)
            df = pd.read_csv(full_path)

            if f1_column_name not in df.columns:
                print(f"Skipping {fname}: '{f1_column_name}' not in columns")
                continue

            # Sort by F1 descending
            top3 = df.sort_values(by=f1_column_name, ascending=False).head(3)

            # Compute average of top 3
            top3_avg = top3[f1_column_name].mean()

             # Extract metadata columns — assumes they are constant across the file
            metadata = {}
            for col in ["test_file", "model", "feature_set"]:
                if col in df.columns:
                    metadata[col] = df[col].iloc[0]
                else:
                    metadata[col] = "N/A"

            # Append summary entry
            summary.append({
                **metadata,
                f"top3_avg_{f1_column_name}": top3_avg
            })

    # Create summary dataframe
    result_df = pd.DataFrame(summary)
    result_df = result_df.sort_values(by=f"top3_avg_{f1_column_name}", ascending=False)

    return result_df

def top3_f1_by_feature_set(csv_file_path, f1_column_name="f1"):
    df = pd.read_csv(csv_file_path)

    if f1_column_name not in df.columns:
        raise ValueError(f"'{f1_column_name}' not found in columns")

    # Group by feature_set
    summaries = []
    grouped = df.groupby("feature_set")

    for feat, group_df in grouped:
        top3 = group_df.sort_values(by=f1_column_name, ascending=False).head(3)
        top3_avg = top3[f1_column_name].mean()

        metadata = {
            "feature_set": feat,
            "model": group_df["model"].iloc[0] if "model" in group_df.columns else "N/A",
            "test_file": group_df["test_file"].iloc[0] if "test_file" in group_df.columns else "N/A",
            f"top3_avg_{f1_column_name}": top3_avg
        }
        summaries.append(metadata)

    result_df = pd.DataFrame(summaries)
    result_df = result_df.sort_values(by=f"top3_avg_{f1_column_name}", ascending=True)

    return result_df

if __name__ == "__main__":
    # folder = "results_20250708"
    # summary_df = top3_f1_summary(folder, f1_column_name="f1")
    # print(summary_df)

    # summary_df.to_csv("results_20250708/summary_top3_f1.csv", index=False)

    csv_path = "out/csv/20250730_203456.csv"
    summary_df = top3_f1_by_feature_set(csv_path, f1_column_name="f1")
    print(summary_df)

    summary_df.to_csv("out/summary_top3_f1_by_feature_set_20250730_203456.csv", index=False)
