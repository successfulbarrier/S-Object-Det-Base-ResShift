from ast import arg
import subprocess
import os
import shutil
shutil.rmtree('output_HR')
os.mkdir('output_HR')

args1 = ["conda", 'run', '-n', 'res', 'python', 'ResShift_jc/main.py', '--input_dir', 'input_LR', '--output_dir', 'output_HR']

args2 = ["conda", 'run', '-n', 'res', 'python', 'ultralytics/models/yolo/detect/predict.py', '--source', 'output_HR']

subprocess.call(args1)

subprocess.call(args2)

