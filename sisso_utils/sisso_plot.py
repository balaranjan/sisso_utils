import sys
import os
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import traceback


def plot_descs(filepath, fontsize=12):
    # filepath is now treated as a directory path containing the data files
    
    # 1. Define expected file paths within the directory
    train_dat_path = os.path.join(filepath, "train.dat")
    plot_data_path = os.path.join(filepath, "plot_data.txt")
    siisso_out_path = os.path.join(filepath, "SISSO.out")

    # 1. Check if train.dat exists
    if not os.path.exists(train_dat_path):
        print(f"Error: 'train.dat' not found in {filepath}")
        sys.exit(1)

    # Variables to store loaded/extracted parameters
    eq1_input = None
    eq2_input = None
    coeff1 = None
    coeff2 = None
    intercept = None
    title = None
    property_name = None
    use_saved = False

    # 2. Check for plot_data.txt or SISSO.out
    if os.path.exists(plot_data_path):
        # Found plot_data.txt, load it (Proceed like before)
        try:
            with open(plot_data_path, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            
            if len(lines) >= 6:
                eq1_input = lines[0]
                eq2_input = lines[1]
                coeffs_str = lines[2]
                intercept_str = lines[3]
                title = lines[4]
                property_name = lines[5]
                
                coeff_parts = coeffs_str.split()
                if len(coeff_parts) == 2:
                    coeff1 = float(coeff_parts[0])
                    coeff2 = float(coeff_parts[1])
                else:
                    raise ValueError("Invalid coefficient format in saved file")
                
                intercept = float(intercept_str)
                use_saved = True
                print(f"Loaded parameters from {plot_data_path}")
            else:
                print("Warning: plot_data.txt found but incomplete. Falling back to SISSO.out or manual input.")
        except Exception as e:
            print(f"Error reading {plot_data_path}: {e}")
            print("Falling back to SISSO.out or manual input.")

    if not use_saved:
        # If plot_data.txt was missing or invalid, check for SISSO.out
        if os.path.exists(siisso_out_path):
            try:
                with open(siisso_out_path, 'r') as f:
                    content = f.readlines()

                # 2D
                i2D = [i for i in range(len(content)) if "2D descriptor (model)" in content[i]][0]
                equations = content[i2D+3:i2D+5]
                equations = [eq.strip().replace("\n", "") for eq in equations]
                equations = [eq[eq.index('[')+1:eq.index(']')] for eq in equations]
                print(equations)
                
                if len(equations) < 2:
                    raise ValueError("Could not extract 2 equations from SISSO.out")
                
                eq1_input = equations[0]
                eq2_input = equations[1]

                # Extract Coefficients (line containing 'coefficients_001:')
                coeffs = content[i2D+5].split(':')[1].split()
                # SISSO uses scientific notation like 0.279...E-02. float() handles this automatically in Python.
                coeff1 = float(coeffs[0])
                coeff2 = float(coeffs[1])
                
                intercept = content[i2D+6].split(':')[1].strip()
                intercept = float(intercept)

                print(f"Extracted parameters from {siisso_out_path}")
                use_saved = True # Successfully loaded params, but still need title/property_name
                
            except Exception as e:
                print(f"Error parsing {siisso_out_path}: {e}")
                print(traceback.format_exc())
                print("Falling back to manual input.")
                use_saved = False

    if not use_saved:
        # Manual Input (Fallback)
        eq1_input = input("Enter equation1 (e.g. 'x1 + x2^2'): ")
        eq2_input = input("Enter equation2 (e.g. 'x1 * x2'): ")
        coeffs_input = input("Enter coefficients1 and 2 (space separated, e.g. '1.5 2.0'): ")
        coeff1, coeff2 = map(float, coeffs_input.split())
        intercept = float(input("Enter intercept (e.g. '0.5'): "))

    # 5. Ask the user for title and property_name if not already obtained
    if title is None:
        title = input("Enter plot title: ")
    
    if property_name is None:
        property_name = input("Enter property name with units: ")

    # Save entered/extracted values to plot_data.txt in the directory
    coeffs_str = f"{coeff1} {coeff2}"
    with open(plot_data_path, 'w') as f:
        f.write(f"{eq1_input}\n")
        f.write(f"{eq2_input}\n")
        f.write(f"{coeffs_str}\n")  
        f.write(f"{intercept}\n")
        f.write(f"{title}\n")
        f.write(f"{property_name}\n")
    print(f"Parameters saved to {plot_data_path}")

    # 1. Parse space separated text file using delimiter=r'\s+'
    df = pd.read_csv(train_dat_path, delimiter=r'\s+')
    print("Head of dataframe:")
    print(df.head())

    # 6. Replace '^' in equations with '**'
    eq1_str = eq1_input.replace("^", "**")
    eq2_str = eq2_input.replace("^", "**")

    df['e1'] = df.eval(eq1_str)
    df['eq2'] = df.eval(eq2_str)

    df['pred'] = df['e1'] * coeff1 + df['eq2'] * coeff2 + intercept

    xlabel = f"Actual {property_name}"
    ylabel = f"Predicted {property_name}"

    df = df.copy()
    y_actual = df['y']
    y_pred = df['pred']
    
    rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))
    mae = np.mean(np.abs(y_actual - y_pred))
    pearson_corr = df[['y', 'pred']].corr().iloc[0, 1]
    
    plt.figure(figsize=(8, 8))
    sns.regplot(x='y', y='pred', data=df)
    
    min_val = min(df['y'].min(), df['pred'].min())
    max_val = max(df['y'].max(), df['pred'].max())
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)

    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    
    plt.xlabel(xlabel, fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)
    plt.title(title, fontsize=fontsize)
    
    textstr = f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nPearson r: {pearson_corr:.2f}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=fontsize,
                   verticalalignment='top', bbox=props)
    
    safe_title = title.replace(" ", "_")
    filepath_out = os.path.join(filepath, f"{safe_title}.png")
    plt.savefig(filepath_out, dpi=300)
    print(f"Plot saved as {filepath_out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python siisso_plot.py <input_directory> [fontsize]")
        sys.exit(1)

    filepath = sys.argv[1]
    
    # Validate that the argument is a directory
    if not os.path.isdir(filepath):
        print(f"Error: '{filepath}' is not a valid directory.")
        sys.exit(1)

    if len(sys.argv) >= 3:
        fontsize = int(sys.argv[2])
    else:
        fontsize = 18
        
    plot_descs(filepath, fontsize)
