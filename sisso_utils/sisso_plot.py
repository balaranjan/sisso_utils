import sys
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def plot_descs(filepath, fontsize=12):
    data_file = "plot_data.txt"

    # Check if plot_data.txt exists to load saved params
    use_saved = False
    if os.path.exists(data_file):
        try:
            with open(data_file, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            
            if len(lines) >= 6: # eq1, eq2, coeffs, intercept, title, property_name
                eq1_input = lines[0]
                eq2_input = lines[1]
                coeffs_str = lines[2]
                intercept_str = lines[3]
                title = lines[4]
                property_name = lines[5]
                
                # Parse coefficients and intercept from saved string
                coeff_parts = coeffs_str.split()
                if len(coeff_parts) == 2:
                    coeff1 = float(coeff_parts[0])
                    coeff2 = float(coeff_parts[1])
                else:
                    raise ValueError("Invalid coefficient format in saved file")
                
                intercept = float(intercept_str)
                use_saved = True
                print(f"Loaded parameters from {data_file}")
        except Exception as e:
            print(f"Error reading {data_file}: {e}")
            print("Falling back to manual input.")
            use_saved = False

    if not use_saved:
        # 2. Ask the user for equation1
        eq1_input = input("Enter equation1 (e.g. 'x1 + x2^2'): ")

        # 3. Ask the user for equation2
        eq2_input = input("Enter equation2 (e.g. 'x1 * x2'): ")

        # 4. Ask the user for coefficients1 and 2, save as float
        coeffs_input = input("Enter coefficients1 and 2 (space separated, e.g. '1.5 2.0'): ")
        coeff1, coeff2 = map(float, coeffs_input.split())

        # 5. Ask the user for intercept, save as float
        intercept = float(input("Enter intercept (e.g. '0.5'): "))

        # Ask the user for title
        title = input("Enter plot title: ")

        # Ask the user for x and y label
        property_name = input("Enter property name with units: ")

        # Save entered values to plot_data.txt
        with open(data_file, 'w') as f:
            f.write(f"{eq1_input}\n")
            f.write(f"{eq2_input}\n")
            f.write(f"{coeffs_input}\n")  # Save the original space-separated string
            f.write(f"{intercept}\n")
            f.write(f"{title}\n")
            f.write(f"{property_name}\n")
        print(f"Parameters saved to {data_file}")

    # 1. Parse space separated text file using delimiter=r'\s+'
    df = pd.read_csv(filepath, delimiter=r'\s+')
    print("Head of dataframe:")
    print(df.head())

    # 6. Replace '^' in equations with '**'
    eq1_str = eq1_input.replace("^", "**")
    eq2_str = eq2_input.replace("^", "**")

    # 7. Create new cols e1, eq2 and calculate equations
    df['e1'] = df.eval(eq1_str)
    df['eq2'] = df.eval(eq2_str)

    # 8. Calculate a new col, named pred
    df['pred'] = df['e1'] * coeff1 + df['eq2'] * coeff2 + intercept

    xlabel = f"Actual {property_name}"
    ylabel = f"Predicted {property_name}"

    # Define consistent fontsize

    # Calculate metrics
    y_actual = df['y']
    y_pred = df['pred']
    
    rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))
    mae = np.mean(np.abs(y_actual - y_pred))
    pearson_corr = df[['y', 'pred']].corr().iloc[0, 1]

    # Plot with 'y' col of df in x and 'pred' col on y. use sns.regplot
    plt.figure(figsize=(8, 8))
    sns.regplot(x='y', y='pred', data=df)
    
    # Make the plot square (have same range for x and y)
    min_val = min(df['y'].min(), df['pred'].min())
    max_val = max(df['y'].max(), df['pred'].max())
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)

    plt.xticks(fontsize=fontsize)
    plt.yticks(fontsize=fontsize)
    
    # Use same fontsize for title, labels, and texts
    plt.xlabel(xlabel, fontsize=fontsize)
    plt.ylabel(ylabel, fontsize=fontsize)
    plt.title(title, fontsize=fontsize)

    # Place metrics in top-left corner of the plot
    textstr = f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nPearson r: {pearson_corr:.2f}"
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=fontsize,
                   verticalalignment='top', bbox=props)

    # Save it as f"{title}.png", dpi=300
    safe_title = title.replace(" ", "_")
    filepath_out = f"{safe_title}.png"
    plt.savefig(filepath_out, dpi=300)
    print(f"Plot saved as {filepath_out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python siisso_plot.py <input_file> [fontsize]")
        sys.exit(1)

    filepath = sys.argv[1]
    if len(sys.argv) >= 3:
        fontsize = int(sys.argv[2])
    else:
        fontsize = 18
        
    plot_descs(filepath, fontsize)