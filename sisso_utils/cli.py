import sys
import argparse

def process_csv():
    """Entry point for ss-process-csv"""
    from siisso_tool.csv_processor import main as csv_main
    
    # csv_processor.py expects sys.argv to be set up properly if it uses sys.argv directly.
    # However, csv_processor's main() function handles argument parsing itself.
    # We need to ensure sys.argv is constructed correctly before calling main().
    
    parser = argparse.ArgumentParser(
        description="Process CSV/Excel files for SISSO: clean columns, handle samples/targets.",
        prog="ss-process-csv"
    )
    parser.add_argument("input_file", help="Path to input CSV or Excel file")
    parser.add_argument("--units", default=None, help="Path to units.csv for column cleaning")
    
    args = parser.parse_args()
    
    # Construct sys.argv as expected by csv_processor.main()
    sys.argv = [
        "ss-process-csv", 
        args.input_file
    ]
    if args.units:
        sys.argv.append(f"--units={args.units}")
        
    csv_main()

def generate_inputs():
    """Entry point for ss-generate-inputs"""
    from siisso_tool.generate_sisso_inputs import main as gen_main
    
    # generate_sisso_inputs already uses argparse correctly in its main function.
    # We just need to ensure sys.argv is clean or let it parse.
    # Since gen_main calls parser.parse_args() which defaults to sys.argv[1:],
    # we can just call it directly after ensuring the entry point name is consistent if needed,
    # but usually argparse ignores sys.argv[0] for parsing logic unless specified.
    
    gen_main()

def plot_model():
    """Entry point for ss-plot-model"""
    from siisso_tool.siisso_plot import plot_descs
    
    parser = argparse.ArgumentParser(
        description="Plot parity plots for SISSO models from train.dat/test.dat.",
        prog="ss-plot-model"
    )
    parser.add_argument("input_file", help="Path to data file (space-separated, e.g., train.dat)")
    parser.add_argument("--fontsize", type=int, default=18, help="Font size for plot elements")
    
    args = parser.parse_args()
    
    plot_descs(args.input_file, args.fontsize)

def pred_model():
    """Entry point for ss-pred-model"""
    from siisso_tool.preds import process_and_plot
    
    parser = argparse.ArgumentParser(
        description="Calculate predictions using saved model parameters and plot results.",
        prog="ss-pred-model"
    )
    parser.add_argument("csv_file", help="Path to CSV file containing new data")
    parser.add_argument("plot_data_file", help="Path to plot_data.txt (contains equations/coeffs)")
    parser.add_argument("col_name", help="Column name in CSV for actual values")
    parser.add_argument("--fontsize", type=int, default=18, help="Font size for plot elements")
    
    args = parser.parse_args()
    
    process_and_plot(args.csv_file, args.plot_data_file, args.col_name, args.fontsize)

def main():
    """Main dispatcher for the package CLI"""
    parser = argparse.ArgumentParser(
        description="SISSO Tools Package",
        prog="siisso-tool"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # 1. ss-process-csv
    p1 = subparsers.add_parser("process-csv", help="Process CSV/Excel for SISSO input")
    p1.set_defaults(func=process_csv)
    p1.add_argument("input_file", help="Path to input CSV or Excel file")
    p1.add_argument("--units", default=None, help="Path to units.csv")

    # 2. ss-generate-inputs
    p2 = subparsers.add_parser("generate-inputs", help="Generate SISSO.in and train.dat")
    p2.set_defaults(func=generate_inputs)
    # generate_sisso_inputs.py has complex args, so we'll parse them in the function itself
    # by capturing all remaining arguments. This is a bit hacky for subparsers but effective 
    # for wrapping existing scripts that have their own argparse setups.
    p2.add_argument("args", nargs="*", help="Pass-through arguments to generate_sisso_inputs")

    # 3. ss-plot-model
    p3 = subparsers.add_parser("plot-model", help="Plot SISSO model results")
    p3.set_defaults(func=plot_model)
    p3.add_argument("input_file", help="Path to data file (e.g., train.dat)")
    p3.add_argument("--fontsize", type=int, default=18)

    # 4. ss-pred-model
    p4 = subparsers.add_parser("pred-model", help="Predict and plot using saved model")
    p4.set_defaults(func=pred_model)
    p4.add_argument("csv_file", help="Path to CSV file")
    p4.add_argument("plot_data_file", help="Path to plot_data.txt")
    p4.add_argument("col_name", help="Column name for actual values")
    p4.add_argument("--fontsize", type=int, default=18)

    parsed_args = parser.parse_args()
    
    if parsed_args.command is None:
        parser.print_help()
        sys.exit(1)
        
    # Handle pass-through args for generate_inputs if needed
    if parsed_args.command == "generate-inputs":
        sys.argv[:] = ["ss-generate-inputs"] + parsed_args.args
    
    parsed_args.func(parsed_args)

if __name__ == "__main__":
    main()