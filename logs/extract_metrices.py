import re
import os

# --- Helper function to calculate averages for a list of data ---
def _compute_group_averages(data, metrics_to_average):
    """Calculates the average for key numerical metrics for a given list of data."""
    if not data:
        return {}

    totals = {metric: 0 for metric in metrics_to_average}
    count = 0
    
    for item in data:
        for metric in metrics_to_average:
            # Only count metrics if they exist and are not None (for validation steps missing grad_norm/mfu)
            if item.get(metric) is not None:
                totals[metric] += item[metric]
        count += 1
    
    averages = {
        metric: total / count
        for metric, total in totals.items() if count > 0 and total > 0 # Avoid division by zero/zero totals
    }
    averages['count'] = count
    return averages


def extract_steps_info(log_file_path):
    """
    Reads the log file, strips ANSI color codes, and extracts step information 
    for both training and validation steps.
    """
    print(f"Reading log file from: {log_file_path}")
    try:
        with open(log_file_path, 'r') as f:
            log_text = f.read()
    except FileNotFoundError:
        print(f"Error: Log file not found at {log_file_path}. Please ensure the training command saved it.")
        return []

    # Strip ANSI Color Codes
    ansi_escape = re.compile(r'\x1B\[[0-9;]*m')
    clean_text = ansi_escape.sub('', log_text)
    
    # Define two patterns: one for training (full metrics) and one for validation (partial metrics)
    
    # Pattern 1: Training Steps (includes grad_norm, tflops, mfu)
    train_pattern = re.compile(
        r'\[titan\].*?step:\s*(\d+)\s*loss:\s*([-\d.]+)\s*grad_norm:\s*([-\d.]+)\s*memory:\s*([-\d\.GiB%\(\)]+)\s*tps:\s*([\d,]+)\s*tflops:\s*([-\d.]+)\s*mfu:\s*([-\d.]+%?)\s*$'
    )
    
    # Pattern 2: Validation Steps (missing grad_norm, tflops, mfu)
    validate_pattern = re.compile(
        r'\[titan\].*?validate step:\s*(\d+)\s*loss:\s*([-\d.]+)\s*memory:\s*([-\d\.GiB%\(\)]+)\s*tps:\s*([\d,]+)\s*$'
    )

    extracted_data = []

    for line in clean_text.splitlines():
        # Try matching validation pattern first (more specific)
        match_val = validate_pattern.search(line)
        if match_val:
            try:
                data = {
                    "type": "validation",
                    "step": int(match_val.group(1)),
                    "loss": float(match_val.group(2)),
                    # Missing metrics are set to None
                    "grad_norm": None, 
                    "tflops": None,
                    "mfu": None,
                    "memory": match_val.group(3).strip(),
                    "tps": int(match_val.group(4).replace(',', '')),
                }
                extracted_data.append(data)
            except ValueError as e:
                print(f"Skipping validation line due to data conversion error: {e} in line: {line[:100]}...")
                continue
                
        # If no validation match, try training pattern
        else:
            match_train = train_pattern.search(line)
            if match_train:
                try:
                    data = {
                        "type": "training",
                        "step": int(match_train.group(1)),
                        "loss": float(match_train.group(2)),
                        "grad_norm": float(match_train.group(3)), 
                        "memory": match_train.group(4).strip(),
                        "tps": int(match_train.group(5).replace(',', '')),
                        "tflops": float(match_train.group(6)),
                        "mfu": float(match_train.group(7).strip().replace('%', ''))
                    }
                    extracted_data.append(data)
                except ValueError as e:
                    print(f"Skipping training line due to data conversion error: {e} in line: {line[:100]}...")
                    continue

    return extracted_data


def calculate_averages(data):
    """
    Groups the data by run type (training/validation) and loss value, then calculates averages.
    """
    if not data:
        return {}

    # Initialize a nested dictionary for grouping: {type: {loss_group: [data]}}
    grouped_data = {
        'training': {'negative_loss': [], 'positive_loss': []},
        'validation': {'negative_loss': [], 'positive_loss': []}
    }
    
    # Group the data
    for item in data:
        loss_key = 'negative_loss' if item['loss'] == -1.0 else 'positive_loss'
        grouped_data[item['type']][loss_key].append(item)
    
    # Define metrics for calculation (metrics missing in validation will be skipped by helper)
    metrics_to_average = ['loss', 'grad_norm', 'tps', 'tflops', 'mfu']
    
    # Calculate averages for all 4 groups
    results = {}
    for run_type, loss_groups in grouped_data.items():
        results[run_type] = {
            loss_key: _compute_group_averages(loss_data, metrics_to_average)
            for loss_key, loss_data in loss_groups.items()
        }
    
    return results


def save_averages_to_file(grouped_averages, output_file_path):
    """
    Saves the calculated averages for all groups to a plain text file.
    """
    if not grouped_averages:
        print("No averages to save.")
        return

    # Ensure the output directory exists
    output_dir = os.path.dirname(output_file_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    def write_group(f, title, averages):
        f.write(f"\n--- {title} ---\n")
        if not averages or averages.get('count', 0) == 0:
            f.write("No steps found in this group.\n")
            return
            
        f.write(f"Total Steps Counted: {averages['count']}\n")
        
        for metric, avg_value in averages.items():
            if metric == 'count':
                continue
            elif metric == 'mfu':
                 f.write(f"  Average Model Flop Utilization (MFU): {avg_value:.2f}%\n")
            elif metric == 'tps':
                f.write(f"  Average Tokens Per Second (TPS): {avg_value:,.0f}\n")
            else:
                f.write(f"  Average {metric.replace('_', ' ').title()}: {avg_value:.4f}\n")


    with open(output_file_path, 'w') as f:
        f.write("--- Training and Validation Run Averages (Grouped by Loss) ---\n")
        f.write("Note: Metrics not present (e.g., Grad_Norm in Validation) are skipped.\n")
        
        # Training Results
        write_group(f, 
                    "Training Steps (Positive Loss / Actual Gradients)", 
                    grouped_averages['training']['positive_loss'])

        write_group(f, 
                    "Training Steps (Negative Loss / Non-Primary Ranks)", 
                    grouped_averages['training']['negative_loss'])
                    
        # Validation Results
        write_group(f, 
                    "Validation Steps (Positive Loss / Actual Validation Metrics)", 
                    grouped_averages['validation']['positive_loss'])

        write_group(f, 
                    "Validation Steps (Negative Loss / Non-Primary Ranks)", 
                    grouped_averages['validation']['negative_loss'])
            
    print(f"\n✅ Grouped averages successfully calculated and saved to {output_file_path}")

# ----------------------------------------------------------------------

# --- Main Execution ---

LOG_FILE_PATH = 'logs/training_log.txt'
OUTPUT_AVERAGES_PATH = 'logs/training_validation_averages.txt' # Updated output name

# 1. Extract the data
steps_data = extract_steps_info(LOG_FILE_PATH)

# 2. Calculate the grouped averages
grouped_averages = calculate_averages(steps_data)

# 3. Save the grouped averages to a dedicated file
save_averages_to_file(grouped_averages, OUTPUT_AVERAGES_PATH)