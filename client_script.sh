#!/bin/bash

INPUT_DIR="inputs"
CSV_FILENAME="experiments/results.csv"
NUM_INSTANCES=12

for ((i=0; i<NUM_INSTANCES; i++))
do
    CONFIG="--pipeline-url http://<IP-ADDRESS-1>:8000/depth --model-host <IP-ADDRESS-2>:8000 --splat-host local"

    echo "Starting instance $i with config:"
    echo "$CONFIG --csv $CSV_FILENAME --input-dir $INPUT_DIR"

    python3 client.py $CONFIG --csv $CSV_FILENAME --input-dir $INPUT_DIR > "logs/log_$i.txt" 2>&1 &

    sleep 10 
done

wait
echo "All processes finished"