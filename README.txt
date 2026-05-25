AT-PSC Code and Results
=======================

This folder contains the code for the AT-PSC adaptive therapy study.

Large trained reinforcement-learning policy files and generated result files are not included in this repository because of file-size limits. They are available from the following Google Drive folder:

https://drive.google.com/drive/folders/1YUe7XJ76uo48lonXs_1CZ_h4_b7AEklk?usp=drive_link

Main files
----------

ATPSC.ipynb
Main notebook for running simulations, RL evaluation, and figure generation.

monthlynewRL.py
RL environment and PPO training code for the full action-space RL strategy, where the action is the treatment window from 0 to 30 days.

monthlynewRL_binary_action.py
RL environment and PPO training code for the two-action RL strategy, where action 0 means no treatment and action 1 means 19 days of treatment in a 30-day cycle.

train_rl_policy.py
Example script for training an RL policy for a selected patient and saving the trained policy as a .pkl file.

Required files
--------------

The trained .pkl policy files are required for running the RL evaluation and policy-visualization parts of ATPSC.ipynb. Please download them from the Google Drive folder above and place them in the same folder as ATPSC.ipynb, because the notebook loads them using relative paths.

The main policy files include:

monthpatient1.3.pkl
monthpatient2.3.pkl
monthpatient3.2.pkl
monthpatient4.1.pkl
monthpatient5.3.pkl
monthpatient6.1.pkl
monthpatient7.2.pkl
monthpatient1515km.pkl
monthpatient1919km4.pkl
monthpatient30302.pkl
monthpatient1515p21.pkl
monthpatient1818p7.pkl
monthpatient1818p61.pkl
monthpatient2222p4.pkl
monthpatient2626p12.pkl
monthpatient3030p51.pkl
monthpatient19191.pkl

Output folder
-------------

The folder total_results/ contains generated figures, tables, and intermediate result files. These files are also provided in the Google Drive folder for reference.

Required packages
-----------------

numpy
pandas
matplotlib
seaborn
scipy
torch
gym
pillow
openpyxl

To install them, run:

pip install numpy pandas matplotlib seaborn scipy torch gym pillow openpyxl

How to run
----------

1. Download the required .pkl files from the Google Drive folder.
2. Place the .pkl files in the same directory as ATPSC.ipynb.
3. Open and run ATPSC.ipynb to reproduce the main analyses and figures.
4. Run train_rl_policy.py only if you want to train a new RL policy.
5. Use monthlynewRL.py for the full RL(0,1,...,30) action space.
6. Use monthlynewRL_binary_action.py for the binary-action setting.
7. Generated results will be saved automatically in the results folders.

