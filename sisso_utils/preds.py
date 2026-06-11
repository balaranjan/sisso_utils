import sys
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np



def process_and_plot(csv_filepath, plot_data_filepath, col_name, fontsize=18):
    """
    1. Reads equations/coeffs from plot_data file.
    2. Calculates predictions for CSV data.
    3. Inserts pred column after col_name.
    4. Plots parity plot with red points for missing/non-numeric actual values.
    """
    
    # 1. Load parameters from text file
    use_saved = False
    if os.path.exists(plot_data_filepath):
        try:
            with open(plot_data_filepath, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            
            if len(lines) >= 6: # eq1, eq2, coeffs, intercept, title, property_name
                eq1_input = lines[0]
                eq2_input = lines[1]
                coeffs_str = lines[2]
                intercept_str = lines[3]
                title = lines[4]
                property_name = lines[5] # Used for labels
                
                coeff_parts = coeffs_str.split()
                if len(coeff_parts) == 2:
                    coeff1 = float(coeff_parts[0])
                    coeff2 = float(coeff_parts[1])
                else:
                    raise ValueError("Invalid coefficient format in saved file")
                
                intercept = float(intercept_str)
                use_saved = True
                print(f"Loaded parameters from {plot_data_filepath}")
        except Exception as e:
            print(f"Error reading {plot_data_filepath}: {e}")
            sys.exit(1)
    else:
        print(f"Parameter file {plot_data_filepath} not found.")
        sys.exit(1)

    if not use_saved:
        print("Failed to load parameters.")
        sys.exit(1)

    # Read CSV
    try:
        df = pd.read_csv(csv_filepath)
    except Exception as e:
        print(f"Error reading {csv_filepath}: {e}")
        sys.exit(1)

    if col_name not in df.columns:
        print(f"Column '{col_name}' not found in CSV.")
        sys.exit(1)

    # 2. Calculate predicted values
    eq1_str = eq1_input.replace("^", "**")
    eq2_str = eq2_input.replace("^", "**")
    
    # It's safer to eval only if columns exist, but SISSO descriptors are usually numeric cols present in the csv
    df['e1'] = df.eval(eq1_str)
    df['eq2'] = df.eval(eq2_str)
    df['pred'] = df['e1'] * coeff1 + df['eq2'] * coeff2 + intercept

    # 3. Place pred column after col_name, save with "_pred" appended to name
    pred_col_name = f"{col_name}_pred"
    
    # Get current order of columns
    cols = list(df.columns)
    
    # If pred_col_name already exists, drop it to avoid duplication
    if pred_col_name in cols:
        df.drop(columns=[pred_col_name], inplace=True)
        cols.remove(pred_col_name)

    # Insert 'pred' (which is calculated in df['pred'] above) into the list after col_name
    idx_of_target = cols.index(col_name)
    cols.insert(idx_of_target + 1, pred_col_name)
    
    # Reorder dataframe columns
    # Note: We need to map the internal 'pred' column we calculated to the new name 'pred_col_name'
    df.rename(columns={'pred': pred_col_name}, inplace=True)
    del cols[cols.index('pred')]
    df = df[cols]
    
    # Drop temporary calculation columns if they are not desired in final csv, 
    # but typically SISSO users want to keep raw descriptors. The prompt asks to "save with _pred appended".
    # We will save the dataframe as is (with reordered cols and renamed pred).
    
    # Clean up temp cols e1, eq2 if they were created for calculation? 
    # Usually SISSO outputs include all descriptors. Let's keep them unless explicitly told to remove.
    # But we should ensure 'pred' key doesn't remain as old name.
    df.rename(columns={'pred': pred_col_name}, inplace=True) # Just in case
    
    # Save the updated CSV
    output_csv_path = csv_filepath.replace('.csv', '_processed.csv')
    df.to_csv(output_csv_path, index=False)
    print(f"Processed data saved to {output_csv_path}")

    # 4. Plot parity plot with specific coloring for invalid actual values
    
    # Identify valid numeric rows for the target column
    # Convert to numeric: coerce errors to NaN
    df_numeric = df.copy()
    df_numeric[col_name] = pd.to_numeric(df_numeric[col_name], errors='coerce')
    
    # Create mask for valid points (Actual is not NaN and Pred is not NaN)
    # Also check pred column
    df_numeric[pred_col_name] = pd.to_numeric(df_numeric[pred_col_name], errors='coerce')
    
    valid_mask = df_numeric[col_name].notna() & df_numeric[pred_col_name].notna()
    
    # Split data for plotting
    df_valid = df_numeric[valid_mask]
    df_invalid = df_numeric[~valid_mask]
    
    plt.figure(figsize=(8, 8))
    
    # Define labels based on property_name from config or default to col_name
    xlabel_text = f"Actual {property_name}"
    ylabel_text = f"Predicted {property_name}"

    # Plot valid points in default color (usually black/blue in sns regplot)
    # We use scatter for manual control of colors, or regplot with hue? 
    # Regplot fits a line. It's better to fit the line on valid data only.
    
    if len(df_valid) > 0:
        sns.regplot(x=col_name, y=pred_col_name, data=df_valid, scatter=False, label="Linear Fit")
        # Plot the points for valid data
        sns.scatterplot(x=col_name, y=pred_col_name, data=df_valid, color='blue', s=50, zorder=3, label="Train Data")
    else:
        print("No valid numeric data found for plotting regression.")

    # Plot invalid points in red

    if len(df_invalid) > 0:
        sns.scatterplot(x=pred_col_name, y=pred_col_name, data=df_invalid, color='red', s=50, zorder=3, label="Missing Data")

    # Set ranges based on valid data only for axis limits
    if len(df_valid) > 0:
        min_val = min(df_valid[col_name].min(), df_valid[pred_col_name].min())
        max_val = max(df_valid[col_name].max(), df_valid[pred_col_name].max())
        
        # Add a small margin if range is too tight or zero
        if max_val == min_val:
            min_val -= 1
            max_val += 1
        # min_val, max_val = 1.1, 4.1
        plt.xlim(min_val, max_val)
        plt.ylim(min_val, max_val)

    plt.xlabel(xlabel_text, fontsize=fontsize)
    plt.ylabel(ylabel_text, fontsize=fontsize)
    plt.title(title if 'title' in locals() else f"Parity Plot: {property_name}", fontsize=fontsize)
    plt.legend(fontsize=fontsize-2)
    
    # Calculate metrics on valid data only
    if len(df_valid) > 0:
        y_actual = df_valid[col_name]
        y_pred = df_valid[pred_col_name]
        
        rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))
        mae = np.mean(np.abs(y_actual - y_pred))
        pearson_corr = df_valid[[col_name, pred_col_name]].corr().iloc[0, 1]

        textstr = f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nPearson r: {pearson_corr:.2f}"
    else:
        textstr = "No valid data for metrics"
        rmse = np.nan
        mae = np.nan
        pearson_corr = np.nan

    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=fontsize,
                   verticalalignment='top', bbox=props)

    safe_title = (title if 'title' in locals() else "Parity_Plot").replace(" ", "_")
    filepath_out = f"{safe_title}_preds.png"
    plt.savefig(filepath_out, dpi=300)
    print(f"Plot saved as {filepath_out}")
    df.to_csv(f"{filepath_out[:-4]}.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python siisso_plot.py <csv_file> <plot_data_txt_file> <col_name> [fontsize]")
        sys.exit(1)

    csv_file = sys.argv[1]
    plot_data_file = sys.argv[2]
    col_name = sys.argv[3]
    
    fontsize = 18
    if len(sys.argv) >= 5:
        try:
            fontsize = int(sys.argv[4])
        except ValueError:
            print("Invalid fontsize, using default 18")
            
    process_and_plot(csv_file, plot_data_file, col_name, fontsize)