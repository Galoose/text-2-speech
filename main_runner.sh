#!/bin/bash

# Create the virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Virtual environment 'venv' does not exist. Creating it..."
    if ! python -m venv "venv"; then
        echo "Error: Failed to create the virtual environment 'venv'." >&2
        return 1
    fi
    echo "Virtual environment 'venv' created successfully."
fi

# Activate the virtual environment
if [ -f "venv/bin/activate" ]; then
    source "venv/bin/activate"
    python -m pip install -qq -r requirements.txt
    echo "Virtual environment 'venv' is now active."
else
    echo "Error: Unable to find the activation script in 'venv'." >&2
    return 1
fi

# Get the file to run from this scripts filename
filename=$(basename "$0")
script="${filename//_runner.sh/}.py"

# Run the python script
echo "Running script: $script"
python $script

# End session
deactivate
echo "Deactivated virtual environment 'venv'."
read -n 1 -p "Press any key to exit..."
kill $PPID