import sys
import os
import csv
import pandas as pd
import numpy as np
import re


dims = {
# counts
'CNAtomCount': 1, 'CNnumberOfEdges': 1, 'CNnumberOfFaces': 1, 'ENVcountAtShortestDist': 1, 'ENVcountFLatShortestDistSL': 1, 'ENVcountFLatShortestSL': 1, 'ENVshortestDistCount': 1, 'ENVshortestDistCountTol': 1, 'ENVshortestDistCountWithinTol': 1, 'ENVshortestSecondFirstDistCount': 1, 'EnVshortestSecondFirstDistCount': 1, 'MendeleevNumber': 1, 'MendeleevNumberWeighted': 1, 'MendeleevNumberWeightedNorm': 1, 'atomicNumber': 1, 'atomicNumberWeighted': 1, 'coordinationNumber': 1, 'coordinationNumberRatio': 1, 'WYKmultiplicityTotal': 1, 'WYKsitesTotal': 1, 'WYKlowestIdentical': 1, 'WYKlowestIdenticalCount': 1,

# dists
'CNcentralAtomToCenterOfMassDist': 2, 'CNshortestDistanceToEdge': 2, 'CNshortestDistanceToFace': 2, 'ENVhomoatomicDistByShortestDist': 2, 'ENVshortestSecondFirstDist': 2, 'ENVshortestSecondFirstDistRatio': 2.2, 'INTdist': 2, 'INTdistSizeRatio': 2.2, 'INTshortestHeteroatomicDistAndAtomSizeRatioUNI': 2, 'INTshortestHeteroatomicDistAndAtomSizeRefinedRatioUNI': 2.2, 'INTshortestHomoatomicDistAndAtomSizeRatioUNI': 2.2, 'INTshortestHomoatomicDistAndAtomSizeRefinedRatioUNI': 2.2, 'INTshortestHomoatomicDistUNI': 2, 'NTshortestHeteroatomicDistUNI': 2, 'polyhedronDistortion': 2.1, 'polyhedronDistortionRatio': 2.2, 'CentralAtomToCMassDist': 2,
'EdgeDist': 2, 'RXdist': 2, 'XcentralToRdist': 2, 'RXdistShortLongRatio': 2.2,

# norms
'GilmanWeightedNorm': 3, 'groupWeightedNorm': 3, 'indexNorm': 3, 'periodWeightedNorm': 3, 'unpairedElectronsWeightedNorm': 3, 'valenceeTotalWeightedNorm': 3, 

# ratios
'INTsizeRatio': 4, 'MartynovBatsanovENRatio': 4, 'PaulingENRatio': 4, 'PaulingRadiusCN12Ratio': 4, 'ZeffRatio': 4, 'atomicWeightRatio': 4, 'bulkModulusRatio': 4, 'cifRadiusRatio': 4, 'cohesiveEnergyRatio': 4, 'densityRatio': 4, 'ionizationEnergyRatio': 4, 'meltingPointKratio': 4, 'ratioClosest': 4, 'ratioClosestRatio': 4, 'specificHeatRatio': 4, 

# percents
'INThighestRefinedPercentAbsUNI': 5, 'INTlowestRefinedPercentAbsUNI': 5, 'INTpercent': 5, 

# volumes
'CNpolyhedronVolume': 6, 'CNvolumeOfInscribedSphere': 6, 'PolyhedonVolume': 6,

# radii
'PaulingRadiusCN12': 7, 'cifRadius': 7, 

# EN
'MartynovBatsanovEN': 8, 'PaulingEN': 8, 

# electron
'Gilman': 9, 'GilmanWeighted': 9, 'unpairedElectrons': 9, 'unpairedElectronsWeighted': 9, 'valenceeTotal': 9, 'valenceeTotalWeighted': 9, 

# else
'CN': 10, 'CNpackingEfficiency': 11, 'INTRef': 12, 'INTfactorR': 13, 'INTrefinedPackingEfficiencyUNI': 11, 'INTsize': 14, 'INTsizeRef': 14, 'WYKlowest': 15, 'Zeff': 16, 'atomicWeightWeighted': 17, 'bulkModulus': 18, 'cohesiveEnergy': 19, 'density': 20, 'group': 21, 'index': 22, 'ionizationEnergy': 19, 'meltingPointK': 23, 'period': 21, 'polyhedron': 24, 'specificHeat': 25, 

'EdgeDistrotion': 26,
'DistrotionFromSq': 26

}


def clean_column_names(df):
    units_csv = os.path.join(os.sep.join(os.path.abspath(__file__).split(os.sep)[:-1]), 'units.csv')
    names = pd.read_csv(units_csv)
    names = dict(zip(names['column_name'].tolist(), names['new_name'].tolist()))

    name_map = {}
    dims_map = {}
    for col in list(df.columns):
        if col not in names or names[col] == "" or pd.isna(names[col]):
            continue
        name_map[col] = names[col]

        col = names[col]
        _col = col.split('_')[0]
        for part in ["Max", "Min", "Sum", "Diff", "Avg"]:
            _col = _col.replace(part, "")
            _col = _col.replace(part.lower(), "")

            if _col in dims:
                dims_map[col] = dims[_col]

    if name_map:
        df.rename(columns=name_map, inplace=True)

    print(f"{len(name_map)} column names cleaned.")
    return df, list(name_map.values()), dims_map


def convert_excel_to_csv(excel_file):
    """Convert an Excel file to CSV and return the path to the new CSV file."""
    df = pd.read_excel(excel_file)
    base_name = os.path.splitext(excel_file)[0]
    csv_file = f"{base_name}.csv"
    df.to_csv(csv_file, index=False)
    print(f"Converted Excel file '{excel_file}' to CSV: '{csv_file}'")
    return csv_file


def load_csv(file_path):
    """Load a CSV file into a DataFrame."""
    return pd.read_csv(file_path)


def prompt_for_sample_name(df, first_cols):
    """
    Check if 'sample_name' column exists. If not, ask user to provide column(s).
    Create new 'sample_name' column by concatenating values with '_'.
    Drop the original columns used.
    """

    if "sample_name" in df.columns:
        print("Column 'sample_name' already exists.")
        return df

    # Print only available columns
    print("\nAvailable columns:")
    for col in first_cols:
        print(f"  - {col}")

    user_input = input("\nEnter column name(s) to use as sample_name (comma-separated): ").strip()
    if not user_input:
        print("No column selected. Exiting.")
        sys.exit(1)

    col_names = [col.strip() for col in user_input.split(",") if col.strip()]

    # Validate that all provided columns exist
    invalid_cols = [col for col in col_names if col not in df.columns]
    if invalid_cols:
        print(f"Error: The following columns do not exist: {invalid_cols}")
        sys.exit(1)

    # Concatenate values with '_' and convert all to str
    def concatenate_values(row):
        return "_".join(str(row[col]) for col in col_names)

    df["sample_name"] = df.apply(concatenate_values, axis=1)

    # Drop the original columns used
    df.drop(columns=col_names, inplace=True)
    print(f"Created 'sample_name' column from: {', '.join(col_names)}")
    print(f"Dropped columns: {', '.join(col_names)}")

    print(len(df.columns))
    df = df[['sample_name', *[c for c in set(df.columns) if c != "sample_name"]]]
    print(len(df.columns))
    return df


def handle_target_column(df, first_cols):
    """
    If 'label' or 'y' is not in column names, ask user for target column name.
    Ensure it is located as the second column (first is sample_name).
    """
    if "label" in df.columns:
        target_col = "label"
    elif "y" in df.columns:
        target_col = "y"
    else:
        # Print available columns for context if needed, but usually just ask.
        feature_cols = [col for col in first_cols if col != "sample_name"]
        if not feature_cols:
            print("Error: No feature columns available to select as target.")
            sys.exit(1)
        
        print("\nAvailable columns for target:")
        for col in feature_cols:
            print(f"  - {col}")

        target_col = input("Enter the target column name: ").strip()
        if not target_col:
            print("No target column selected. Exiting.")
            sys.exit(1)
        
        # Validate target exists
        if target_col not in df.columns:
            print(f"Error: Column '{target_col}' does not exist.")
            sys.exit(1)

    # Ensure target column is second (after sample_name)
    cols = list(df.columns)
    if "sample_name" not in cols:
        print("Error: 'sample_name' column not found.")
        sys.exit(1)

    sample_idx = cols.index("sample_name")
    
    # If target is already second, do nothing. Otherwise, move it.
    if cols[sample_idx + 1] == target_col:
        print(f"Target column '{target_col}' is already in the correct position (second).")
        return df

    target_idx = cols.index(target_col)

    # Remove target from current position and insert at index sample_idx + 1
    cols.pop(target_idx)
    cols.insert(sample_idx + 1, target_col)
    df = df[cols]

    df.rename(columns={target_col: 'y'}, inplace=True)
    print(f"Target column '{target_col}' is now the second column.")
    return df


def remove_columns_with_same_values(df, feature_cols):
    cols_to_remove = []
    for col in feature_cols:
        vals = df[col].values
        if len(np.unique(vals)) == 1:
            cols_to_remove.append(col)
        elif np.mean(vals)/np.std(vals) > 200:
            cols_to_remove.append(col)

    print(f"Removing columns with same/similar values {cols_to_remove}")
    df = df.drop(cols_to_remove, axis=1)
    return df


def drop_highly_correlated_columns(df, first_cols, threshold=0.9):
    """
    Removes columns from the DataFrame that have a Pearson correlation coefficient
    greater than `threshold` with any preceding column in `feature_cols`.
    """
    feature_cols = [col for col in df.columns if col not in first_cols]

    # 1. Identify numeric columns within feature_cols
    numeric_cols = [col for col in feature_cols if col in df.columns and pd.api.types.is_numeric_dtype(df[col])]
    
    # If no numeric cols, return original df and cols
    if not numeric_cols:
        return df, feature_cols
    
    # 2. Calculate correlation matrix only for numeric columns
    corr_matrix = df[numeric_cols].corr().abs()

    # Alternative robust approach: Greedy removal based on original order
    keep_cols = []
    dropped_set = set()
    
    for col in feature_cols:
        # If already marked for drop (via previous step), skip
        if col in dropped_set:
            continue
            
        # Check correlation with already kept columns
        if col in numeric_cols:
            is_highly_correlated = False
            for kept_col in keep_cols:
                # Only check correlation if kept_col is also numeric and exists in corr_matrix
                if kept_col in numeric_cols and kept_col in corr_matrix.index:
                    corr_val = corr_matrix.loc[col, kept_col]
                    if pd.notna(corr_val) and corr_val > threshold:
                        is_highly_correlated = True
                        break
            
            if is_highly_correlated:
                dropped_set.add(col)
            else:
                keep_cols.append(col)
        else:
            # Non-numeric cols are always kept (can't compute pearson correlation)
            keep_cols.append(col)

    print(f"Removed {len(feature_cols) - len(keep_cols)}")

    new_cols = []
    for col in first_cols:
        if col in df.columns:
            new_cols.append(col)
    new_cols.extend(keep_cols)
    
    return df[new_cols]


def prompt_for_columns_to_remove(df, first_cols):
    """Ask user to list columns to be removed."""
    # Print only available columns (excluding sample_name and usually target, but here just features)
    feature_cols = [col for col in first_cols if col not in ["sample_name", "y", "label"]]
    
    print("\nAvailable columns:")
    for col in feature_cols:
        print(f"  - {col}")

    user_input = input("\nEnter columns to remove (comma-separated), or press Enter to keep all: ").strip()
    if not user_input:
        print("No additional columns removed by user.")
        return df

    cols_to_remove = [col.strip() for col in user_input.split(",") if col.strip()]

    # Validate columns
    invalid_cols = [col for col in cols_to_remove if col not in df.columns]
    if invalid_cols:
        print(f"Error: The following columns do not exist: {invalid_cols}")
        sys.exit(1)

    # Do not allow removing sample_name
    if "sample_name" in cols_to_remove:
        print("Error: Cannot remove 'sample_name' column.")
        sys.exit(1)
        
    df.drop(columns=cols_to_remove, inplace=True)
    print(f"Removed columns: {', '.join(cols_to_remove)}")

    return df


def save_csv(df, input_file):
    """Save the processed DataFrame as CSV with '_processed' suffix."""
    base_name = os.path.splitext(input_file)[0]
    output_file = f"{base_name}_processed.csv"
    df.to_csv(output_file, index=False)
    print(f"\nSaved processed data to: '{output_file}'")


def main():
    if len(sys.argv) < 2:
        print("Usage: python csv_processor.py <input_file> [--units=units.csv]")
        sys.exit(1)

    input_file = sys.argv[1]

    # Check for --units argument
    for arg in sys.argv[2:]:
        if arg.startswith("--units="):
            units_csv = arg.split("=")[1]

    # If Excel file, convert to CSV
    if input_file.endswith(".xlsx") or input_file.endswith(".xls"):
        input_file = convert_excel_to_csv(input_file)

    # Load CSV
    print(f"Loading file: {input_file}")
    df = load_csv(input_file)

    # Clean column names (replace / and -, rename specific patterns)
    df, renamed, dims = clean_column_names(df)
    renamed = sorted(list(set(renamed)))

    first_cols = sorted(list(set([col for col in df.columns if col not in renamed])))
    df = df[[*first_cols, *renamed]]
 
    print(first_cols, 'code' in renamed)
    # Handle sample_name column
    df = prompt_for_sample_name(df, first_cols)

    # Handle units (includes drop logic if units.csv provided)
    # df = handle_units(df, units_csv)

    # Handle target column
    df = handle_target_column(df, first_cols)

    # remove cols with same vals
    # df = remove_columns_with_same_values(df, renamed)

    first_cols.extend(['sample_name', 'y', 'label'])
    # df = drop_highly_correlated_columns(df, first_cols, threshold=0.9)

    # Prompt for columns to remove
    first_cols = [col for col in df.columns if col not in renamed]
    df = prompt_for_columns_to_remove(df, first_cols)

    # insert dims
    dims_row = {}
    for col in df.columns:
        if col == "sample_name":
            dims_row[col] = "units"
        elif col in dims:
            dims_row[col] = dims[col]
        else:
            dims_row[col] = ''

    df = pd.concat([pd.DataFrame([dims_row], columns=df.columns), df]).reset_index(drop=True)
    print(f"Out units col len {len(df.columns)}")

    # Save as CSV with _processed suffix
    df = df.loc[:, ~df.columns.duplicated(keep='first')]
    print(f"Out df save len {len(df.columns)}")
    save_csv(df, input_file)


if __name__ == "__main__":
    main()