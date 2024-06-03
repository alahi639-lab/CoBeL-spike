import os
import shutil

# Define the directory to search and the files to look for
search_dir = "../data"
script_path = "../analysis/analysis_runner.py"
required_files = [
    'network_params_spikingnet.json',
    'sim_params.json',
    'env_params.json',
    'grid_pos.json',
    'trials_params.dat'
]

def find_folders(search_dir, required_files):
    """Find folders containing all required files."""
    matching_folders = []
    for root, dirs, files in os.walk(search_dir):
        if all(req_file in files for req_file in required_files):
            matching_folders.append(root)
    return matching_folders


def run_analysis_script():
    """Run the analysis_runner.py script."""

    

def copy_files_run_analysis(folders, required_files):
    """Copy required files from each folder to the current directory."""
    for folder in folders:
        for req_file in required_files:
#            os.system("rm "+ req_file)
            src_file_path = os.path.join(folder, req_file)
            shutil.copy(src_file_path, '.')
        os.system("python3 "+ script_path)

# Main process
folders_with_required_files = find_folders(search_dir, required_files)

if folders_with_required_files:
        copy_files_run_analysis(folders_with_required_files, required_files)
else:
    print("No folders containing all required files were found.")
