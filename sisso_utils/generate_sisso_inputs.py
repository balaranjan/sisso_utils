#!/usr/bin/env python
# coding: utf-8
"""
generate_sisso_inputs.py
Generates SISSO.in and train.dat files from a CSV dataset.
Supports both regression (ptype=1) and classification (ptype=2).
Features are grouped by units found in the second row of the CSV.
"""

import argparse
import pandas as pd
import sys
from collections import defaultdict
try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Generate SISSO input files (SISSO.in & train.dat) from a CSV or XLSX dataset.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    # 1. Make csv_file required positional argument
    parser.add_argument("csv_file", help="Path to the input CSV or XLSX file")
    
    # 2. Optional --sample-col with default None
    parser.add_argument("--sample-col", default=None, 
                        help="Column name for sample identifiers (e.g., 'material', 'ID'). "
                             "If omitted, checks for 'sample_name'. If not found, prompts user.")
    
    # 3. Optional --target-col with default None
    parser.add_argument("--target-col", default=None, 
                        help="Column name for the target/label variable. "
                             "If omitted, prompts user to select from remaining columns.")
    
    # 4. Optional --ptype with default None
    parser.add_argument("--ptype", type=int, default=None, choices=[1, 2],
                        help="Property type: 1=Regression, 2=Classification. If omitted, prompts user.")
    
    # Features argument removed as we auto-detect remaining columns
    
    # SISSO Parameters (optional, with defaults)
    parser.add_argument("--desc-dim", type=int, default=2,
                        help="Descriptor dimension (desc_dim). Typically 1-3. <=3 for classification.")
    parser.add_argument("--rung", type=int, default=2,
                        help="Feature construction rung (max operator combinations)")
    parser.add_argument("--opset", type=str, default="(+)(-)(*)(/)(exp)(exp-)(^-1)(^2)(^3)",
                        help="Operator set for feature construction")
    parser.add_argument("--maxcomplexity", type=int, default=4,
                        help="Maximum number of operators per feature")
    parser.add_argument("--subs-sis", type=int, default=10000,
                        help="SIS subspace size (same for all dimensions unless specified)")
    parser.add_argument("--cv-fold", type=int, default=5,
                        help="Cross-validation folds. 1 or 0 for classification, usually 5 for regression.")
    parser.add_argument("--nm-output", type=int, default=1000,
                        help="Number of top candidate descriptors to output")
    
    return parser.parse_args()

def prompt_for_column(prompt_msg, available_cols, exclude_col=None):
    """Helper to interactively ask user for a column name."""
    print(f"⚠️ {prompt_msg}")
    print(f"Available columns: {available_cols}")
    if exclude_col:
        print(f"(Excluding '{exclude_col}')")
    
    while True:
        try:
            col = input("Enter column name: ")
            # Check if exists in available
            if col not in available_cols:
                print("❌ Column not found in CSV. Try again.")
                continue
            # Check exclusions
            if exclude_col and col == exclude_col:
                print(f"❌ Cannot use '{exclude_col}' as it is already assigned. Try again.")
                continue
            return col
        except EOFError:
            sys.exit(1)

def load_and_validate_data(args):
    """Load CSV/XLSX, validate columns, and determine features/dimensions."""
    
    # Handle XLSX conversion to CSV
    import os
    input_path = args.csv_file
    
    if input_path.lower().endswith('.xlsx'):
        if not HAS_OPENPYXL:
            print("❌ Error: 'openpyxl' library is required to read .xlsx files.")
            print("   Install it using: pip install openpyxl")
            sys.exit(1)
            
        # Generate a temporary CSV name (same basename as input but .csv)
        base_name = os.path.splitext(input_path)[0]
        csv_output_path = f"{base_name}.csv"
        
        try:
            print(f"📖 Reading XLSX file: {input_path}")
            # Read xlsx directly using pandas (which relies on openpyxl)
            df_full = pd.read_excel(input_path, engine='openpyxl')
            
            # Save as CSV for subsequent processing steps that expect CSV format
            df_full.to_csv(csv_output_path, index=False)
            print(f"✅ Converted XLSX to CSV: {csv_output_path}")
            
            # Update args.csv_file so the rest of the function uses the new CSV path
            args.csv_file = csv_output_path
            
        except Exception as e:
            print(f"❌ Error reading XLSX file: {e}")
            sys.exit(1)
    else:
        # Standard CSV reading
        try:
            df_full = pd.read_csv(args.csv_file)
        except Exception as e:
            print(f"❌ Error reading CSV: {e}")
            sys.exit(1)

    available_cols = list(df_full.columns)
    print(f"✅ Loaded data ({args.csv_file}) with columns: {available_cols}")

    # 2. Determine sample_col
    sample_col = args.sample_col
    if sample_col is None:
        if "sample_name" in available_cols:
            sample_col = "sample_name"
            print("ℹ️  Using default 'sample_name' as sample column.")
        else:
            sample_col = prompt_for_column("Sample identifier column not specified.", available_cols)

    # 3. Determine target_col
    target_col = args.target_col
    if target_col is None:
        remaining = [c for c in available_cols if c != sample_col]
        if "label" in remaining:
            target_col = "label"
        elif "y" in remaining:
            target_col = "y"
        else:
            target_col = prompt_for_column("Target variable column not specified.", remaining, exclude_col=sample_col)
        print(f"ℹ️  Using default '{target_col}' as target column.")

    # 4. Determine Features (All columns except sample and target)
    features = [c for c in available_cols if c != sample_col and c != target_col]
    
    if not features:
        print("❌ No feature columns found after excluding sample and target.")
        sys.exit(1)

    # 4. Determine ptype interactively if not provided
    ptype = args.ptype
    if ptype is None:
        while True:
            try:
                val = input("Enter Property Type (1=Regression, 2=Classification): ")
                if val in ('1', '2'):
                    ptype = int(val)
                    break
                print("❌ Invalid choice. Please enter 1 or 2.")
            except EOFError:
                sys.exit(1)

    # Filter dataframe to keep only relevant columns and drop NaNs
    subset_cols = features + [target_col, sample_col]
    df = df_full[subset_cols].copy()
    
    # Check for NaNs in features and target (SISSO requires complete data)
    nan_count = df[features + [target_col]].isna().sum().sum()
    if nan_count > 0:
        print(f"⚠️  Warning: {nan_count} missing values found in features/target. Dropping rows with NaNs.")
        df.dropna(subset=features + [target_col], inplace=True)
        if df.empty:
            print("❌ Dataset is empty after dropping NaNs.")
            sys.exit(1)

    # Validate numeric types for features
    non_numeric = [f for f in features if not pd.api.types.is_numeric_dtype(df[f])]
    if non_numeric:
        print(f"⚠️  Warning: Non-numeric features detected: {non_numeric}. Converting to float.")
        df[non_numeric] = df[non_numeric].apply(pd.to_numeric, errors='coerce')
        
        # Re-check NaNs after conversion
        nan_count_post = df[features].isna().sum().sum()
        if nan_count_post > 0:
            print(f"⚠️  Warning: {nan_count_post} features could not be converted to numeric. Dropping affected rows.")
            df.dropna(subset=non_numeric, inplace=True)
            if df.empty:
                print("❌ Dataset is empty after dropping non-numeric NaNs.")
                sys.exit(1)

    # 5. Derive Dimensions from the second row (Units) of the ORIGINAL CSV
    # We assume Row 0 = Headers, Row 1 = Units/Labels for dimensions
    print("\n📐 ASSIGNING DIMENSIONS FROM CSV UNIT ROW")
    
    feat_dims = {}
    groups = defaultdict(list)
    
    # Check if we have a second row in the original dataframe that isn't data
    # Usually index 0 is header, index 1 is units. 
    # If len(df_full) == 1, no unit row available.
    
    has_unit_row = False
    if len(df_full.index) > 1:
        try:
            # Get the second row values for feature columns
            unit_series = df_full.iloc[0][features]

            if df_full.iloc[0][sample_col] == "units":
    
                # Map features to their unit string
                for f in features:
                    u_val = str(unit_series[f]).strip()
                    
                    # Heuristic: If it's purely numeric or empty, treat as 'dimensionless' or ignore grouping?
                    # SISSO dimclass groups by integer codes. 
                    # We group features that have identical unit strings together.
                    
                    if u_val == "" or u_val.lower() in ["nan", "none"]:
                        u_val = "dimensionless"
                    
                    # Check if it looks like a number (which shouldn't be a unit label usually, unless it's an index)
                    # For robustness, we just group by exact string match.

                    groups[u_val].append(f)
                
                has_unit_row = True
            
        except Exception as e:
            print(f"⚠️  Could not parse unit row from CSV (index 1): {e}")

    if has_unit_row:
        # Assign dimension codes based on unique unit strings found
        dim_counter = 1
        for unit_str, feats_in_group in sorted(groups.items()):
            print(f"   • Group '{unit_str}': {feats_in_group} -> Dimension {dim_counter}")
            for f in feats_in_group:
                feat_dims[f] = dim_counter
            dim_counter += 1
            
        # Handle any features not captured (e.g. if df_full didn't have enough rows for all)
        missing_feats = [f for f in features if f not in feat_dims]
        if missing_feats:
            print(f"   • Features with no unit info: {missing_feats} -> Dimension {dim_counter}")
            for f in missing_feats:
                feat_dims[f] = dim_counter
                
    else:
        # Fallback: If no second row exists or parsing failed, use interactive fragment grouping
        print("ℹ️  No valid unit row detected. Falling back to fragment-based grouping.")
        
        # Re-implement simple fragment grouping from original script
        groups = defaultdict(list)
        for f in features:
            if '_' in f:
                parts = f.split('_')
                frag = parts[-1] # Use last part as key
                groups[frag].append(f)
            else:
                groups[f].append(f)
                
        print("\n📐 INTERACTIVE DIMENSION ASSIGNMENT")
        for frag, feats in sorted(groups.items()):
            print(f"   • Group '{frag}': {feats}")
            
        # Interactive prompt for each group if fallback needed
        for frag, feats in sorted(groups.items()):
            while True:
                try:
                    dim = int(input(f"\nEnter dimension code for group '{frag}' (int >= 1): "))
                    if dim < 1:
                        print("⚠️  Dimension code must be >= 1. Try again.")
                        continue
                    break
                except ValueError:
                    print("⚠️  Invalid input. Please enter an integer.")
            
            for f in feats:
                feat_dims[f] = dim

    return df, sample_col, target_col, features, feat_dims, ptype

def build_dimclass_string(features, feat_dims):
    """Generate SISSO dimclass string '(start:end)(start:end)...'"""
    # Sort features by their dimension code, then alphabetically for stability
    sorted_feats = sorted(features, key=lambda x: (feat_dims[x], x))
    
    parts = []
    
    if not sorted_feats:
        return ""
        
    current_dim = feat_dims[sorted_feats[0]]
    count = 1
    start = 1  # SISSO uses 1-based indexing for features
    
    for i in range(1, len(sorted_feats)):
        next_dim = feat_dims[sorted_feats[i]]
        if next_dim == current_dim:
            count += 1
        else:
            parts.append(f"({start}:{start + count - 1})")
            start += count
            current_dim = next_dim
            count = 1
    # Append last group
    parts.append(f"({start}:{start + count - 1})")
    
    return "'" + "".join(parts) + "'"

def write_train_dat(df, sample_col, target_col, features, feat_dims, ptype):
    """Write train.dat formatted for SISSO."""
    # Sort features by dimension code for consistent output
    sorted_feats = sorted(features, key=lambda x: feat_dims[x])
    
    header_cols = [sample_col]
    if ptype == 1:
        header_cols.append("y")
    header_cols.extend(sorted_feats)
    
    header_str = " ".join(header_cols) + "\n"
    
    with open("train.dat", "w") as f_out:
        f_out.write(header_str)
        
        if ptype == 1:  # Regression
            df.sort_values(sample_col, inplace=True)
            for _, row in df.iterrows():
                line = f"{row[sample_col]} {row[target_col]:.6f} "
                for feat in sorted_feats:
                    line += f"{row[feat]:.6f} "
                f_out.write(line + "\n")
        else:  # Classification
            # SISSO expects samples grouped by class order.
            # Target value is NOT written in train.dat for classification; 
            # grouping is defined by nsample structure in SISSO.in.
            
            classes = sorted(df[target_col].unique())
            print(f"📊 Classification Classes detected: {classes}")
            
            for c_idx, cls in enumerate(classes):
                subset = df[df[target_col] == cls].sort_values(sample_col)
                for _, row in subset.iterrows():
                    line = f"{row[sample_col]} "
                    for feat in sorted_feats:
                        line += f"{row[feat]:.6f} "
                    f_out.write(line + "\n")

def write_sisso_in(ptype, nsample_str, desc_dim, rung, opset, maxcomplexity, 
                   dim_class, subs_sis, cv_fold, nm_output, nsf):
    if ptype == 2:
        nsample_str = f"({nsample_str})"
    """Generate SISSO.in configuration file."""
    template = f"""!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
! Keywords for the target properties
!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
ptype={ptype}              ! property type 1: continuous regression, 2: categorical classification
ntask=1                    ! number of tasks (properties or maps) 1: single-task learning, >1: multi-task
nsample={nsample_str}      ! (#data in group1,#data in group2,...). If ntask>1, separate by comma
desc_dim={desc_dim}        ! dimension of the descriptor (<=3 for classification. 3 is often unstable)
restart=.false.            ! set .true. to continue an unfinished job

!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
! Keywords for feature construction (FC) and sure independence screening (SIS)
! FC recursively does H*Phi->Phi, where H: operator set, Phi: feature space. Repeats = rung.
! Implemented:(+)(-)(*)(/)(exp)(exp-)(^-1)(^2)(^3)(sqrt)(cbrt)(log)(|-|)(scd)(^6)(sin)(cos)
! scd: standard Cauchy distribution
!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
nsf={nsf}                 ! number of input scalar features in train.dat
rung={rung}               ! rung of the feature space to construct
opset='{opset}'           ! SAME operator set for recursive FC. Otherwise, comma-separate per rung
maxcomplexity={maxcomplexity}    ! max operators allowed per generated feature
dimclass={dim_class}      ! group features by dimension/unit; those not in () are dimensionless
maxfval_lb=1e-3           ! features with max abs value < this will be ignored
maxfval_ub=1e5            ! features with max abs value > this will be ignored
subs_sis={subs_sis}       ! SAME SIS subspace size for all dimensions. Comma-separate per dim if needed
CV_fold={cv_fold}         ! cross-validation folds

!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
! Keywords for descriptor identification via sparsifying operator
!>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
method='L0'               ! sparsification method: L0 norm
isconvex=(1,1)            ! are domains convex? 1: YES; 0: NO
width=0.001               ! boundary tolerance for classification
nm_output={nm_output}     ! top candidate models to output
"""
    with open("SISSO.in", "w") as f_out:
        f_out.write(template)

def main():
    args = parse_arguments()
    
    # 1. Load, Validate, Assign Dimensions (returns df, sample_col, target_col, features, feat_dims, ptype)
    df, sample_col, target_col, features, feat_dims, ptype = load_and_validate_data(args)
    
    print(f"\n✅ Final Dataset: {len(df)} samples with {len(features)} feature(s).")
    print(f"📊 Property Type: {'Regression' if ptype==1 else 'Classification'}")
    
    # 3. Build dimclass string
    dim_class_str = build_dimclass_string(features, feat_dims)
    print(f"\n📦 Generated dimclass: {dim_class_str}")
    
    # 5. Calculate nsf (number of scalar features) for SISSO.in
    nsf = len(features)
    
    # 6. Determine nsample string for SISSO.in
    # Regression: single group count -> "N"
    # Classification: comma-separated counts per class -> "N1,N2,..."
    if ptype == 1:
        nsample_str = str(len(df))
    else:
        classes = sorted(df[target_col].unique())
        class_counts = df[target_col].value_counts(sort=False).sort_index().values
        # Convert to string list joined by commas
        nsample_str = ",".join(map(str, class_counts))

    # 7. Write output files
    print("\n📝 Writing train.dat...")
    write_train_dat(df, sample_col, target_col, features, feat_dims, ptype)
    
    print("📝 Writing SISSO.in...")
    write_sisso_in(
        ptype=ptype, 
        nsample_str=nsample_str, 
        desc_dim=args.desc_dim,
        rung=args.rung,
        opset=args.opset,
        maxcomplexity=args.maxcomplexity,
        dim_class=dim_class_str,
        subs_sis=args.subs_sis,
        cv_fold=args.cv_fold,
        nm_output=args.nm_output,
        nsf=nsf
    )

    print("\n✅ Success! Generated 'train.dat' and 'SISSO.in'.")
    print("   Run SISSO using: siisso SISSO.in\n")

if __name__ == "__main__":
    main()