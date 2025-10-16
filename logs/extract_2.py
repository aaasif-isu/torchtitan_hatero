import re
import os
import statistics
from collections import defaultdict

# --- Helper function to calculate mean, median, and standard deviation ---
def _compute_group_metrics(data, metrics_to_calculate):
    """Calculates mean, median, and standard deviation for key metrics."""
    if not data:
        return {}

    metrics_dict = {}

    for metric in metrics_to_calculate:
        # Collect all non-None numerical values for the current metric
        values = [item[metric] for item in data if item.get(metric) is not None]
        
        if values:
            metrics_dict[f"mean_{metric}"] = statistics.mean(values)
            metrics_dict[f"median_{metric}"] = statistics.median(values)
            
            # Standard deviation requires at least two data points
            if len(values) > 1:
                metrics_dict[f"stdev_{metric}"] = statistics.stdev(values)
            else:
                metrics_dict[f"stdev_{metric}"] = 0.0 # No variability
        
    metrics_dict['count'] = len(data)
    return metrics_dict


def extract_steps_info(log_file_path):
    """
    Reads the log file, strips ANSI color codes, and extracts step information 
    for training and validation, explicitly capturing the RANK ID.
    """
    print(f"Reading log file from: {log_file_path}")
    try:
        with open(log_file_path, 'r') as f:
            log_text = f.read()
    except FileNotFoundError:
        print(f"Error: Log file not found at {log_file_path}.")
        return []

    # Strip ANSI Color Codes
    ansi_escape = re.compile(r'\x1B\[[0-9;]*m')
    clean_text = ansi_escape.sub('', log_text)
    
    # --- RANK-AWARE REGEX PATTERNS ---
    rank_prefix = r'\[titan\] \[RANK (\d+)\].*?'
    
    # Pattern 1: Training Steps (full metrics)
    train_pattern = re.compile(
        rank_prefix + 
        r'step:\s*(\d+)\s*loss:\s*([-\d.]+)\s*grad_norm:\s*([-\d.]+)\s*memory:\s*([-\d\.GiB%\(\)]+)\s*tps:\s*([\d,]+)\s*tflops:\s*([-\d.]+)\s*mfu:\s*([-\d.]+%?)\s*$'
    )
    
    # Pattern 2: Validation Steps (partial metrics)
    validate_pattern = re.compile(
        rank_prefix + 
        r'validate step:\s*(\d+)\s*loss:\s*([-\d.]+)\s*memory:\s*([-\d\.GiB%\(\)]+)\s*tps:\s*([\d,]+)\s*$'
    )

    extracted_data = []

    for line in clean_text.splitlines():
        # Try matching training pattern
        match_train = train_pattern.search(line)
        if match_train:
            try:
                # Groups start at 1 for Rank ID, 2 for Step, etc.
                data = {
                    "type": "training",
                    "rank": int(match_train.group(1)),
                    "step": int(match_train.group(2)),
                    "loss": float(match_train.group(3)),
                    "grad_norm": float(match_train.group(4)),
                    "memory": match_train.group(5).strip(),
                    "tps": int(match_train.group(6).replace(',', '')),
                    "tflops": float(match_train.group(7)),
                    "mfu": float(match_train.group(8).strip().replace('%', ''))
                }
                extracted_data.append(data)
            except ValueError:
                continue

        # Try matching validation pattern
        match_val = validate_pattern.search(line)
        if match_val:
            try:
                # Groups start at 1 for Rank ID, 2 for Step, etc.
                data = {
                    "type": "validation",
                    "rank": int(match_val.group(1)),
                    "step": int(match_val.group(2)),
                    "loss": float(match_val.group(3)),
                    "grad_norm": None, 
                    "tflops": None,
                    "mfu": None,
                    "memory": match_val.group(4).strip(),
                    "tps": int(match_val.group(5).replace(',', '')),
                }
                extracted_data.append(data)
            except ValueError:
                continue

    return extracted_data


def calculate_rank_statistics(data):
    """
    Groups data by run type, rank, and loss type, then calculates statistics for each rank.
    """
    if not data:
        return {}

    # Initialize a dictionary for nested grouping: {type: {rank_id: {loss_type: [data]}}}
    grouped_data = {
        'training': defaultdict(lambda: {'negative_loss': [], 'positive_loss': []}),
        'validation': defaultdict(lambda: {'negative_loss': [], 'positive_loss': []})
    }
    
    # Group the data by run type, rank, and loss type
    for item in data:
        run_type = item['type']
        rank_id = item['rank']
        loss_key = 'positive_loss' if item['loss'] > -1.0 else 'negative_loss'
        
        grouped_data[run_type][rank_id][loss_key].append(item)
    
    # Define metrics for calculation
    metrics_to_calculate_train = ['loss', 'grad_norm', 'tps', 'tflops', 'mfu']
    metrics_to_calculate_val = ['loss', 'tps']
    
    results = {'training': {}, 'validation': {}}
    
    for run_type, rank_groups in grouped_data.items():
        metrics_list = metrics_to_calculate_train if run_type == 'training' else metrics_to_calculate_val
        for rank_id, loss_groups in rank_groups.items():
            results[run_type][rank_id] = {
                loss_key: _compute_group_metrics(loss_data, metrics_list)
                for loss_key, loss_data in loss_groups.items()
            }
    
    return results


def save_rank_statistics_to_file(rank_statistics, output_file_path):
    """
    Saves the calculated statistics (mean, median, stdev) for each rank to a file.
    """
    if not rank_statistics:
        print("No statistics to save.")
        return

    output_dir = os.path.dirname(output_file_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    def write_stats_group(f, title, metrics_dict, formatting):
        f.write(f"\n--- {title} ---\n")
        if metrics_dict.get('count', 0) == 0:
            f.write("No steps found in this group.\n")
            return
            
        f.write(f"Total Steps Counted: {metrics_dict['count']}\n")
        
        for key, value in metrics_dict.items():
            if key == 'count':
                continue
            
            # Determine metric name and statistic type
            parts = key.split('_')
            stat_type = parts[0]
            metric_name = '_'.join(parts[1:]) 
            
            # Use appropriate formatting
            format_spec = formatting.get(metric_name, ".4f") # Default is .4f
            suffix = "%" if metric_name == "mfu" else ""
            
            # Corrected f-string usage
            f.write(f"  {stat_type.title():<6} {metric_name.replace('_', ' ').title():<10}: {value:{format_spec}}{suffix}\n")


    with open(output_file_path, 'w') as f:
        f.write("--- Training and Validation Statistics (Mean, Median, StDev) ---\n")
        f.write("-" * 60 + "\n")
        
        for run_type, rank_results in rank_statistics.items():
            f.write(f"\n==================================================\n")
            f.write(f"| {run_type.upper()} STATISTICS |")
            f.write(f"\n==================================================\n")
            
            for rank_id in sorted(rank_results.keys()):
                # CORRECTED format map: removed leading ':'
                formatting_map = {
                    "tps": ",.0f",
                    "mfu": ".4f",
                    "loss": ".4f",
                    "grad_norm": ".4f",
                    "tflops": ".4f"
                }
                
                # Check if this rank is the one computing the final loss (positive loss count > 0)
                is_loss_rank = run_type == 'training' and \
                               rank_results[rank_id].get('positive_loss', {}).get('count', 0) > 0
                               
                rank_role = "LOSS/FINAL STAGE" if is_loss_rank else "INTERMEDIATE STAGE"

                f.write(f"\n##################################################")
                f.write(f"\n# STATISTICS FOR RANK {rank_id} ({rank_role})")
                f.write(f"\n##################################################")

                # Actual Metrics (Loss > -1.0)
                if rank_results[rank_id]['positive_loss'].get('count', 0) > 0:
                    write_stats_group(f, 
                                f"Rank {rank_id} - Actual {run_type.title()} Metrics (Loss > -1.0)", 
                                rank_results[rank_id]['positive_loss'],
                                formatting_map)
                
                # Pipeline Throughput Stats (Loss = -1.0)
                if rank_results[rank_id]['negative_loss'].get('count', 0) > 0:
                    write_stats_group(f, 
                                f"Rank {rank_id} - Pipeline Throughput Stats (Loss = -1.0)", 
                                rank_results[rank_id]['negative_loss'],
                                formatting_map)
            
    print(f"\n✅ Rank-wise statistics successfully calculated and saved to {output_file_path}")

# ----------------------------------------------------------------------

# --- Main Execution ---

LOG_FILE_PATH = 'logs/training_log.txt' 
OUTPUT_STATS_PATH = 'logs/training_statistics_full.txt'

# 1. Extract the data by explicitly capturing the RANK ID
steps_data = extract_steps_info(LOG_FILE_PATH)

# 2. Calculate the rank-wise statistics
rank_statistics = calculate_rank_statistics(steps_data)

# 3. Save the rank-wise statistics to a dedicated file
save_rank_statistics_to_file(rank_statistics, OUTPUT_STATS_PATH)